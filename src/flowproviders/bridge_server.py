"""An optional WSGI endpoint for an operator's own model runtime.

This implements the explicit ``bridge_adapters`` wire contract, not a hosted
service API. The supplied callbacks own model loading, inference, job storage
and cancellation. Importing or constructing the app performs no network or
filesystem I/O and starts no server. It supplies no OAuth or public hosting.

For a local development process, an operator may explicitly run::

    import os
    from wsgiref.simple_server import make_server
    from flowproviders.bridge_server import BridgeApplication

    # local_submit must accept InferenceRequest and return InferenceResult.
    app = BridgeApplication(local_submit, token=os.environ["FLOWPROVIDERS_BRIDGE_TOKEN"])
    with make_server("127.0.0.1", 8765, app) as server:
        server.serve_forever()

``wsgiref`` is a development reference server. An operator deploying a runtime
elsewhere must provide its own server, TLS, access policy and resource limits.
Without a token the app accepts only a loopback REMOTE_ADDR; proxy forwarding
headers are not trusted. Do not put a tokenless app behind a public proxy.
Request deadlines are passed to handlers, not enforced by background threads.

WSGI contracts: https://peps.python.org/pep-3333/
Reference server: https://docs.python.org/3/library/wsgiref.html
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import ipaddress
import json
import re
from collections.abc import Callable, Mapping
from http import HTTPStatus
from typing import Any

from .errors import DomainError, ErrorCode, InvalidInputError
from .universal_types import (
    InferenceRequest,
    InferenceResult,
    InputFile,
    MAX_BODY_BYTES,
    MAX_TRANSFER_BYTES,
)

_REQUEST_FIELDS = frozenset({
    "provider", "operation", "model", "inputs", "parameters", "files",
    "timeout_seconds", "max_response_bytes",
})
_FILE_FIELDS = frozenset({"filename", "mime_type", "size_bytes", "sha256", "base64"})
_READ_CHUNK = 1024 * 1024
_ERRORS: dict[ErrorCode, tuple[int, str]] = {
    ErrorCode.INVALID_INPUT: (400, "The inference request is invalid."),
    ErrorCode.SCHEMA_VIOLATION: (400, "The inference request does not match the required schema."),
    ErrorCode.SCOPE_DENIED: (403, "The requested operation is not permitted."),
    ErrorCode.CAPABILITY_UNAVAILABLE: (501, "The requested capability is unavailable."),
    ErrorCode.REVISION_CONFLICT: (409, "The requested operation conflicts with the current revision."),
    ErrorCode.STATE_MISMATCH: (409, "The requested operation conflicts with the current state."),
    ErrorCode.CONTEXT_OVERFLOW: (413, "The inference request exceeds the supported context."),
    ErrorCode.BUDGET_UNAVAILABLE: (429, "The inference budget is unavailable."),
    ErrorCode.SOURCE_UNAVAILABLE: (503, "A required inference source is unavailable."),
    ErrorCode.MODEL_UNAVAILABLE: (503, "The requested model is unavailable."),
    ErrorCode.TOOL_FAILURE: (502, "An inference dependency failed."),
    ErrorCode.TIMEOUT: (504, "The inference operation timed out."),
    ErrorCode.CANCELLED: (409, "The inference operation was cancelled."),
    ErrorCode.INDETERMINATE: (503, "The inference outcome is uncertain; check its status before resubmitting."),
    ErrorCode.INTERNAL_ERROR: (500, "The bridge could not complete the request."),
}


class _HTTPFailure(Exception):
    def __init__(self, status: int, code: str, message: str, *, headers: tuple[tuple[str, str], ...] = ()) -> None:
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers


def _invalid() -> _HTTPFailure:
    return _HTTPFailure(400, "invalid_input", "The bridge request is invalid.")


def _internal() -> _HTTPFailure:
    return _HTTPFailure(500, "internal_error", "The bridge could not complete the request.")


def _bound(value: int) -> int:
    if type(value) is not int or not 1 <= value <= MAX_TRANSFER_BYTES:
        raise InvalidInputError("Bridge byte limits must be integers between one byte and 512 MiB.")
    return value


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON key")
        value[key] = item
    return value


def _nonfinite(_: str) -> Any:
    raise ValueError("Non-finite JSON")


def _identifier(value: Any) -> str:
    if (not isinstance(value, str) or not 1 <= len(value) <= 512
            or value in {".", ".."} or any(ord(char) < 32 or ord(char) == 127 for char in value)):
        raise _invalid()
    return value


def _file(record: Any) -> InputFile:
    if not isinstance(record, dict) or set(record) != _FILE_FIELDS:
        raise _invalid()
    size, encoded, digest = record["size_bytes"], record["base64"], record["sha256"]
    if (type(size) is not int or not 0 <= size <= MAX_TRANSFER_BYTES
            or not isinstance(encoded, str) or len(encoded) != 4 * ((size + 2) // 3)
            or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
        raise _invalid()
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise _invalid() from None
    if len(data) != size or not hmac.compare_digest(hashlib.sha256(data).hexdigest(), digest):
        raise _invalid()
    return InputFile(record["filename"], data, record["mime_type"])


def _request(value: Any) -> InferenceRequest:
    if (not isinstance(value, dict) or set(value) - _REQUEST_FIELDS
            or not {"provider", "operation"} <= set(value)):
        raise _invalid()
    files = value.get("files", {})
    if not isinstance(files, dict) or len(files) > 32:
        raise _invalid()
    decoded = {name: _file(record) for name, record in files.items()}
    return InferenceRequest(**{**value, "files": decoded})


def _json_bytes(value: Any, limit: int) -> bytes:
    """Serialize without emitting any partial response or exceeding its bound."""
    output = bytearray()
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for chunk in encoder.iterencode(value):
        encoded = chunk.encode("utf-8")
        if len(encoded) > limit - len(output):
            raise _internal()
        output.extend(encoded)
    return bytes(output)


class BridgeApplication:
    """A bounded, synchronous WSGI adapter around operator-supplied handlers.

    ``POST /inference`` calls ``submit`` once. ``GET /jobs/{job_id}`` calls
    ``poll`` and ``DELETE /jobs/{job_id}`` calls ``cancel`` when supplied.
    The job identifier is opaque, including any slash already decoded by the
    WSGI server. No callback is retried and no job state is fabricated or saved.
    A job handler may raise KeyError for an unknown job.

    All valid result objects return HTTP 200; their explicit normalized status
    distinguishes completed, pending and failed inference. DomainError codes
    receive static messages, never the handler's potentially sensitive message.
    Other exceptions and invalid handler results become a generic HTTP 500.

    ``max_body_bytes`` and ``max_output_bytes`` independently bound their JSON
    wire bodies, including base64 expansion, with a maximum of 512 MiB each.
    If the output bound cannot fit even an error object, the error body is empty.
    The supplied WSGI server is responsible for connection/read timeouts.
    """

    def __init__(
        self,
        submit: Callable[[InferenceRequest], InferenceResult],
        poll: Callable[[str], InferenceResult] | None = None,
        cancel: Callable[[str], InferenceResult] | None = None,
        token: str | None = None,
        max_body_bytes: int = MAX_BODY_BYTES,
        *,
        max_output_bytes: int = MAX_BODY_BYTES,
    ) -> None:
        if not callable(submit) or any(handler is not None and not callable(handler) for handler in (poll, cancel)):
            raise InvalidInputError("Bridge handlers must be callable.")
        if token is not None and (
            not isinstance(token, str) or not 1 <= len(token) <= 8192
            or any(not 33 <= ord(char) <= 126 for char in token)
        ):
            raise InvalidInputError("A bridge token must be bounded nonempty ASCII text without whitespace.")
        self._submit = submit
        self._poll = poll
        self._cancel = cancel
        self._token = token.encode("ascii") if token is not None else None
        self.max_body_bytes = _bound(max_body_bytes)
        self.max_output_bytes = _bound(max_output_bytes)

    def _authorize(self, environ: Mapping[str, Any]) -> None:
        if self._token is None:
            try:
                address = environ.get("REMOTE_ADDR", "")
                peer = ipaddress.ip_address(address) if isinstance(address, str) else None
            except (ValueError, TypeError):
                peer = None
            mapped = getattr(peer, "ipv4_mapped", None)
            if peer is None or not (peer.is_loopback or (mapped is not None and mapped.is_loopback)):
                raise _HTTPFailure(403, "scope_denied", "Tokenless bridge access is limited to loopback clients.")
            return
        authorization = environ.get("HTTP_AUTHORIZATION", "")
        candidate = b""
        if isinstance(authorization, str) and len(authorization) <= 8199 and authorization[:7].lower() == "bearer ":
            try:
                candidate = authorization[7:].encode("ascii")
            except UnicodeError:
                pass
        if not hmac.compare_digest(candidate, self._token):
            raise _HTTPFailure(401, "unauthorized", "Bridge authentication is required.",
                               headers=(("WWW-Authenticate", "Bearer"),))

    def _read(self, environ: Mapping[str, Any]) -> InferenceRequest:
        media_type = environ.get("CONTENT_TYPE", "")
        if not isinstance(media_type, str) or len(media_type) > 1024:
            raise _HTTPFailure(415, "unsupported_media_type", "The bridge requires UTF-8 application/json.")
        media, *parameters = media_type.split(";")
        if media.strip().lower() != "application/json":
            raise _HTTPFailure(415, "unsupported_media_type", "The bridge requires UTF-8 application/json.")
        for parameter in parameters:
            name, separator, value = parameter.partition("=")
            if name.strip().lower() == "charset" and (not separator or value.strip().strip('"').lower() not in {"utf-8", "utf8"}):
                raise _HTTPFailure(415, "unsupported_media_type", "The bridge requires UTF-8 application/json.")
        length = environ.get("CONTENT_LENGTH")
        if length is None or length == "":
            raise _HTTPFailure(411, "length_required", "Content-Length is required for bridge submissions.")
        if (not isinstance(length, str) or len(length) > 10
                or not re.fullmatch(r"[0-9]+", length) or environ.get("HTTP_TRANSFER_ENCODING")):
            raise _invalid()
        size = int(length)
        if size > self.max_body_bytes:
            raise _HTTPFailure(413, "request_too_large", "The bridge request exceeds its byte limit.")
        stream = environ.get("wsgi.input")
        if not callable(getattr(stream, "read", None)):
            raise _invalid()
        data = bytearray()
        while len(data) < size:
            amount = min(size - len(data), _READ_CHUNK)
            try:
                chunk = stream.read(amount)
            except (OSError, ValueError):
                raise _invalid() from None
            if not isinstance(chunk, bytes) or not chunk or len(chunk) > amount:
                raise _invalid()
            data.extend(chunk)
        try:
            value = json.loads(data.decode("utf-8"), object_pairs_hook=_object, parse_constant=_nonfinite)
        except (ValueError, UnicodeError, RecursionError):
            raise _invalid() from None
        return _request(value)

    @staticmethod
    def _path(environ: Mapping[str, Any]) -> str:
        path = environ.get("PATH_INFO", "")
        if not isinstance(path, str) or len(path) > 4096:
            raise _invalid()
        try:
            # PEP 3333 represents URI bytes as Latin-1 strings. The WSGI server
            # has already percent-decoded the path; never unquote it again.
            return path.encode("latin-1").decode("utf-8")
        except UnicodeError:
            raise _invalid() from None

    def _response(self, result: Any, *, request: InferenceRequest | None = None, job_id: str | None = None) -> bytes:
        if not isinstance(result, InferenceResult):
            raise _internal()
        if request is not None and (result.provider != request.provider or result.operation != request.operation):
            raise _internal()
        if job_id is not None and result.job_id != job_id:
            raise _internal()
        try:
            if result.job_id is not None:
                _identifier(result.job_id)
            if result.status in {"queued", "running"} and result.job_id is None:
                raise _internal()
            if (not isinstance(result.model, str) or len(result.model) > 512
                    or any(ord(char) < 32 for char in result.model)):
                raise _internal()
            # Refuse enormous embedded outputs before allocating their base64.
            if sum(4 * ((len(artifact.data) + 2) // 3) for artifact in result.artifacts if artifact.data is not None) > self.max_output_bytes:
                raise _internal()
            return _json_bytes(result.to_dict(include_data=True), self.max_output_bytes)
        except Exception:
            # All failures here describe a handler result, never client input.
            raise _internal() from None

    def _dispatch(self, environ: Mapping[str, Any]) -> bytes:
        self._authorize(environ)
        path = self._path(environ)
        method = environ.get("REQUEST_METHOD")
        if path == "/inference":
            if method != "POST":
                raise _HTTPFailure(405, "method_not_allowed", "This bridge endpoint requires POST.", headers=(("Allow", "POST"),))
            request = self._read(environ)
            return self._response(self._submit(request), request=request)
        if path.startswith("/jobs/"):
            identifier = _identifier(path[len("/jobs/"):])
            if method not in {"GET", "DELETE"}:
                raise _HTTPFailure(405, "method_not_allowed", "This bridge endpoint requires GET or DELETE.", headers=(("Allow", "GET, DELETE"),))
            handler = self._poll if method == "GET" else self._cancel
            if handler is None:
                raise _HTTPFailure(501, "capability_unavailable", "This bridge does not provide the requested job operation.")
            try:
                result = handler(identifier)
            except KeyError:
                raise _HTTPFailure(404, "job_not_found", "The requested bridge job was not found.") from None
            return self._response(result, job_id=identifier)
        raise _HTTPFailure(404, "not_found", "The requested bridge endpoint was not found.")

    def __call__(self, environ: Mapping[str, Any], start_response: Callable[..., Any]) -> list[bytes]:
        status, extra_headers = 200, ()
        try:
            body = self._dispatch(environ)
        except Exception as error:
            if isinstance(error, _HTTPFailure):
                failure = error
            elif isinstance(error, DomainError):
                code = getattr(error, "code", ErrorCode.INTERNAL_ERROR)
                if not isinstance(code, ErrorCode):
                    code = ErrorCode.INTERNAL_ERROR
                status, message = _ERRORS[code]
                failure = _HTTPFailure(status, code.value, message)
            else:
                failure = _internal()
            status, extra_headers = failure.status, failure.headers
            try:
                body = _json_bytes({"error": {"code": failure.code, "message": failure.message}}, self.max_output_bytes)
            except Exception:
                body = b""
        if environ.get("REQUEST_METHOD") == "HEAD":
            body = b""
        headers = [("Content-Type", "application/json; charset=utf-8"),
                   ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                   ("X-Content-Type-Options", "nosniff"), *extra_headers]
        start_response(f"{status} {HTTPStatus(status).phrase}", headers)
        return [body]


__all__ = ["BridgeApplication"]
