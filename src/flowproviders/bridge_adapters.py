"""Pure codecs for Gradio and an explicitly configured FlowProviders bridge.

Gradio uses an app root, an explicit ``api_name`` and positional ``data``. The
HTTP contract is documented at:
https://gradio.app/guides/querying-gradio-apps-with-curl
https://gradio.app/guides/server-mode
The poll transport must return bounded SSE text (or UTF-8 bytes), not parse it
as JSON. No browser login, Space discovery, upload or cancellation is inferred.

The generic bridge is OUR opt-in wire contract, not an external site's API:
POST /inference receives InferenceRequest.to_dict(), with an explicit ``base64``
field added to every file descriptor. Responses use InferenceResult.to_dict
(include_data=True): ``status`` is required, embedded artifact bytes use
``base64``, and asynchronous responses include ``job_id``. GET /jobs/{job_id}
returns that same result schema. DELETE /jobs/{job_id} requests cancellation.
Only an operator-configured service implementing that contract can use it.
Authentication, allowed roots and all HTTP calls remain transport-owned.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import Any
from urllib.parse import quote

from .errors import CapabilityUnavailableError, InvalidInputError, SchemaViolationError
from .universal_types import (
    Artifact,
    InferenceRequest,
    InferenceResult,
    JOB_STATES,
    MAX_TRANSFER_BYTES,
    PreparedRequest,
    ProviderSpec,
    json_copy,
)

_DEFAULT_LIMIT = 16 * 1024 * 1024
_MAX_SSE_EVENTS = 10000
_API_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}\Z")
_BRIDGE_PROTOCOL = "flowproviders-bridge-v1"


def _check(identity: InferenceRequest | InferenceResult, spec: ProviderSpec) -> str:
    if identity.provider != spec.id:
        raise InvalidInputError("Bridge request and provider specification must match.")
    if spec.adapter not in {"gradio", "bridge"}:
        raise CapabilityUnavailableError("This provider has no configured bridge codec.")
    return spec.adapter


def _api_name(value: Any) -> str:
    if isinstance(value, str) and value.startswith("/"):
        value = value[1:]
    if not isinstance(value, str) or not _API_NAME.fullmatch(value):
        raise InvalidInputError("An explicit single Gradio api_name from the app's API page is required.")
    return value


def _selected_api(request: InferenceRequest, options: Mapping[str, Any]) -> str:
    native = request.payload().get("api_name")
    configured = options.get("api_name")
    if native is not None and configured is not None and _api_name(native) != _api_name(configured):
        raise InvalidInputError("Requested and configured Gradio endpoint names must agree.")
    return _api_name(configured if configured is not None else native)


def _job_id(value: Any, *, schema: bool = False) -> str:
    error = SchemaViolationError if schema else InvalidInputError
    if not isinstance(value, str) or not value or len(value) > 512 or value in {".", ".."} or any(ord(c) < 32 for c in value):
        raise error("A bounded bridge job identifier is required.")
    return value


def _limit(identity: InferenceRequest | InferenceResult) -> int:
    value = identity.max_response_bytes if isinstance(identity, InferenceRequest) else identity.metadata.get("max_response_bytes", _DEFAULT_LIMIT)
    if type(value) is not int or not 1 <= value <= MAX_TRANSFER_BYTES:
        raise SchemaViolationError("Invalid saved bridge response limit.")
    return value


def _json(value: Any, limit: int) -> Any:
    try:
        return json_copy(value, limit=limit)
    except InvalidInputError:
        raise SchemaViolationError("The bridge returned invalid or oversized JSON.") from None


def prepare_bridge(
    request: InferenceRequest, spec: ProviderSpec, options: Mapping[str, Any]
) -> PreparedRequest:
    """Prepare one explicit Gradio call or one operator-defined bridge call."""
    family = _check(request, spec)
    if family == "gradio":
        if request.files:
            raise InvalidInputError("Gradio HTTP calls require file URLs in data; upload bytes through a separate supported upload workflow.")
        body = request.payload()
        endpoint = _selected_api(request, options)
        body.pop("api_name", None)
        if not isinstance(body.get("data"), list):
            raise InvalidInputError("Gradio requires a positional data array matching the app's API schema.")
        if request.model:
            raise InvalidInputError("Select Gradio models through the endpoint's native data schema, not a generic model field.")
        return PreparedRequest("POST", f"/gradio_api/call/{endpoint}", json=body)

    body = request.to_dict()
    for name, file in request.files.items():
        body["files"][name]["base64"] = base64.b64encode(file.content).decode("ascii")
    return PreparedRequest("POST", "/inference", json=body)


def _artifact_records(records: Any, limit: int) -> tuple[Artifact, ...]:
    if not isinstance(records, list):
        raise SchemaViolationError("Bridge artifacts must be an array.")
    result: list[Artifact] = []
    decoded_size = 0
    for record in records:
        if not isinstance(record, dict):
            raise SchemaViolationError("Bridge artifact descriptors must be objects.")
        uri, mime, kind = record.get("uri"), record.get("mime_type"), record.get("kind", "file")
        if uri is not None and (not isinstance(uri, str) or not uri or any(ord(c) < 32 for c in uri)):
            raise SchemaViolationError("Invalid bridge artifact URI.")
        if mime is not None and (not isinstance(mime, str) or not mime or any(ord(c) < 32 for c in mime)):
            raise SchemaViolationError("Invalid bridge artifact media type.")
        if not isinstance(kind, str) or not kind or len(kind) > 100:
            raise SchemaViolationError("Invalid bridge artifact kind.")
        data = None
        if "base64" in record:
            encoded = record["base64"]
            if not isinstance(encoded, str):
                raise SchemaViolationError("Embedded bridge artifacts require base64 strings.")
            try:
                data = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error):
                raise SchemaViolationError("The bridge returned invalid base64 artifact data.") from None
            decoded_size += len(data)
            if decoded_size > limit:
                raise SchemaViolationError("Embedded bridge artifacts exceed the response byte bound.")
            if "size_bytes" in record and (type(record["size_bytes"]) is not int or record["size_bytes"] != len(data)):
                raise SchemaViolationError("Bridge artifact size does not match its bytes.")
            if "sha256" in record and record["sha256"] != hashlib.sha256(data).hexdigest():
                raise SchemaViolationError("Bridge artifact checksum does not match its bytes.")
        if uri is None and data is None:
            raise SchemaViolationError("A bridge artifact requires a URI or embedded bytes.")
        result.append(Artifact(uri=uri, data=data, mime_type=mime, kind=kind))
    return tuple(result)


def result_from_dict(
    response: Mapping[str, Any], identity: InferenceRequest | InferenceResult
) -> InferenceResult:
    """Read the explicit bridge result schema; missing status is never success."""
    if not isinstance(response, Mapping):
        raise SchemaViolationError("A bridge response must be a result object.")
    limit = _limit(identity)
    value = _json(dict(response), limit)
    for key, expected in (("provider", identity.provider), ("operation", identity.operation)):
        if key in value and value[key] != expected:
            raise SchemaViolationError("The bridge returned a result for a different provider or operation.")
    status = value.get("status")
    if not isinstance(status, str) or status not in JOB_STATES:
        raise SchemaViolationError("The bridge must return an explicit normalized job status.")
    previous_id = identity.job_id if isinstance(identity, InferenceResult) else None
    identifier = value.get("job_id", previous_id)
    if identifier is not None:
        identifier = _job_id(identifier, schema=True)
    if previous_id is not None and identifier != previous_id:
        raise SchemaViolationError("The bridge returned a different job identifier.")
    if status in {"queued", "running"} and identifier is None:
        raise SchemaViolationError("An asynchronous bridge result requires job_id.")
    model = value.get("model", identity.model)
    if not isinstance(model, str) or len(model) > 512 or any(ord(c) < 32 for c in model):
        raise SchemaViolationError("The bridge returned an invalid model identifier.")
    usage, metadata = value.get("usage", {}), value.get("metadata", {})
    if not isinstance(usage, dict) or not isinstance(metadata, dict):
        raise SchemaViolationError("Bridge usage and metadata must be objects.")
    saved = dict(identity.metadata) if isinstance(identity, InferenceResult) else {}
    saved.update(metadata)
    saved.update({"bridge_protocol": _BRIDGE_PROTOCOL, "max_response_bytes": limit})
    # Provider extensions remain accessible without changing the stable result fields.
    extra = {key: item for key, item in value.items() if key not in {
        "provider", "operation", "model", "status", "job_id", "output", "artifacts", "usage", "metadata",
    }}
    if extra:
        saved["bridge_extensions"] = extra
    return InferenceResult(identity.provider, identity.operation, model, status, identifier,
                           output=value.get("output"), artifacts=_artifact_records(value.get("artifacts", []), limit),
                           usage=usage, metadata=saved)


def decode_bridge(
    request: InferenceRequest, spec: ProviderSpec, response: dict[str, Any] | bytes | str,
    content_type: str = "application/json", *, options: Mapping[str, Any] | None = None,
) -> InferenceResult:
    """Decode acknowledgement; options persist the selected Gradio api_name."""
    family = _check(request, spec)
    if not isinstance(response, dict):
        raise SchemaViolationError("Bridge submission requires a JSON object response.")
    if family == "bridge":
        return result_from_dict(response, request)
    value = _json(response, request.max_response_bytes)
    endpoint = _selected_api(request, options or {})
    metadata = {"api_name": endpoint, "max_response_bytes": request.max_response_bytes,
                "bridge_protocol": "gradio-call"}
    if "error" in value or "detail" in value:
        return InferenceResult(request.provider, request.operation, request.model, status="failed",
                               output=value, metadata=metadata)
    identifier = _job_id(value.get("event_id"), schema=True)
    metadata["poll_url"] = f"/gradio_api/call/{endpoint}/{quote(identifier, safe='')}"
    return InferenceResult(request.provider, request.operation, request.model, status="queued",
                           job_id=identifier, output=value, metadata=metadata)


def prepare_bridge_poll(
    result: InferenceResult, spec: ProviderSpec, options: Mapping[str, Any]
) -> PreparedRequest:
    family = _check(result, spec)
    identifier = quote(_job_id(result.job_id), safe="")
    if family == "bridge":
        return PreparedRequest("GET", f"/jobs/{identifier}")
    endpoint = _api_name(result.metadata.get("api_name"))
    if "api_name" in options and _api_name(options["api_name"]) != endpoint:
        raise InvalidInputError("A Gradio job must be polled through its original endpoint.")
    return PreparedRequest("GET", f"/gradio_api/call/{endpoint}/{identifier}",
                           headers={"Accept": "text/event-stream"}, response_format="text")


def _sse_events(response: str | bytes, limit: int) -> Iterator[tuple[str, Any]]:
    if isinstance(response, bytes):
        if len(response) > limit:
            raise SchemaViolationError("Gradio SSE exceeds the response byte bound.")
        try:
            text = response.decode("utf-8-sig")
        except UnicodeError:
            raise SchemaViolationError("Gradio SSE must be UTF-8 text.") from None
    elif isinstance(response, str):
        try:
            if len(response.encode("utf-8")) > limit:
                raise SchemaViolationError("Gradio SSE exceeds the response byte bound.")
        except UnicodeError:
            raise SchemaViolationError("Gradio SSE must be UTF-8 text.") from None
        text = response.removeprefix("\ufeff")
    else:
        raise SchemaViolationError("Gradio polling expects bounded SSE text, not a JSON result.")
    event, data = "message", []
    count = 0
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # A trailing line ending alone is not a blank event delimiter.
    for line in lines:
        if not line:
            if data:
                count += 1
                if count > _MAX_SSE_EVENTS:
                    raise SchemaViolationError("Gradio SSE contains too many events.")
                try:
                    value = json.loads("\n".join(data))
                except (ValueError, TypeError, RecursionError):
                    raise SchemaViolationError("Gradio SSE event data must be finite JSON.") from None
                yield event, _json(value, limit)
            event, data = "message", []
        elif line.startswith(":"):
            continue
        else:
            field, separator, value = line.partition(":")
            if separator and value.startswith(" "):
                value = value[1:]
            if field == "event":
                event = value
            elif field == "data":
                data.append(value)
    if data:
        raise SchemaViolationError("Gradio SSE ended inside an event.")


def _gradio_artifacts(value: Any) -> tuple[Artifact, ...]:
    result: list[Artifact] = []
    seen: set[str] = set()

    def visit(item: Any) -> None:
        if isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            meta = item.get("meta")
            if isinstance(meta, dict) and meta.get("_type") == "gradio.FileData":
                uri, mime = item.get("url"), item.get("mime_type")
                if isinstance(uri, str) and uri and uri not in seen:
                    # Server-local path/orig_name are never treated as downloadable URLs.
                    seen.add(uri)
                    media_type = mime if isinstance(mime, str) else None
                    top = media_type.split("/", 1)[0] if media_type else "file"
                    result.append(Artifact(uri=uri, mime_type=media_type,
                                           kind=top if top in {"image", "audio", "video"} else "file"))
            else:
                for child in item.values():
                    visit(child)
    visit(value)
    return tuple(result)


def decode_bridge_poll(
    previous: InferenceResult, spec: ProviderSpec, response: dict[str, Any] | bytes | str
) -> InferenceResult:
    """Decode a bridge JSON result or a complete bounded Gradio SSE response."""
    family = _check(previous, spec)
    if family == "bridge":
        if not isinstance(response, dict):
            raise SchemaViolationError("A bridge poll requires a JSON result object.")
        return result_from_dict(response, previous)
    _api_name(previous.metadata.get("api_name"))
    _job_id(previous.job_id)
    result = previous
    count = 0
    terminal = False
    for event, value in _sse_events(response, _limit(previous)):
        count += 1
        if event == "heartbeat":
            continue
        if terminal:
            raise SchemaViolationError("Gradio SSE contains data after a terminal event.")
        metadata = {**result.metadata, "gradio_event": event}
        if event in {"complete", "generating"}:
            if not isinstance(value, list):
                raise SchemaViolationError("Gradio output data must be an array.")
            terminal = event == "complete"
            result = replace(result, status="succeeded" if terminal else "running", output=value,
                             artifacts=_gradio_artifacts(value) if terminal else (), metadata=metadata)
        elif event == "error":
            terminal = True
            result = replace(result, status="failed", output=value, artifacts=(), metadata=metadata)
        else:
            result = replace(result, status="unknown", output=value, artifacts=(), metadata=metadata)
    if not count:
        raise SchemaViolationError("Gradio returned no SSE events.")
    return result


def prepare_bridge_cancel(
    result: InferenceResult, spec: ProviderSpec, options: Mapping[str, Any]
) -> PreparedRequest | None:
    family = _check(result, spec)
    if result.done or family == "gradio":
        return None
    return PreparedRequest("DELETE", "/jobs/" + quote(_job_id(result.job_id), safe=""))
