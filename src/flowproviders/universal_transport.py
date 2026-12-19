"""Bounded native HTTP transport shared by universal inference adapters.

Destinations come from an audited ProviderSpec or explicit operator options,
never from a prompt. Artifact downloads use a separate unauthenticated request.
No HTTP redirect, provider retry, account rotation or paid fallback is implicit.
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import unquote, urlsplit

import httpx

from .configuration import valid_api_key
from .contracts import ProviderAPIError
from .errors import CapabilityUnavailableError, InvalidInputError, ScopeDeniedError
from .protocols import parse_json
from .secrets import CaptureRedactor
from .temporary import allocate_file
from .universal_types import Artifact, MAX_TRANSFER_BYTES, PreparedRequest, ProviderSpec


def checked_url(value: str, *, loopback: bool = False, query: bool = False) -> str:
    """Validate an explicit HTTPS URL, with optional literal loopback HTTP."""
    if not isinstance(value, str) or not value or len(value) > 8192 or any(ord(c) <= 32 or ord(c) == 127 for c in value):
        raise InvalidInputError("A bounded absolute HTTP destination is required.")
    try:
        parts = urlsplit(value)
        host = parts.hostname
        port = parts.port
    except ValueError:
        raise InvalidInputError("Invalid HTTP destination.") from None
    if not host or parts.username is not None or parts.password is not None or parts.fragment or (parts.query and not query):
        raise InvalidInputError("HTTP destinations must not contain userinfo, fragments or unexpected queries.")
    if "\\" in value or port == 0:
        raise InvalidInputError("Invalid HTTP destination.")
    local = False
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    if parts.scheme != "https" and not (parts.scheme == "http" and loopback and local):
        raise ScopeDeniedError("HTTPS or explicitly configured literal loopback HTTP is required.")
    # Reject encoded separators and traversal before httpx can normalize a URL.
    decoded = parts.path
    for _ in range(3):
        decoded = unquote(decoded)
    if "\\" in decoded or any(ord(c) < 32 for c in decoded) or any(p in {".", ".."} for p in decoded.split("/")):
        raise ScopeDeniedError("HTTP paths must not traverse the configured API root.")
    return value


def _origin(value: str) -> tuple[str, str | None, int]:
    p = urlsplit(value)
    return p.scheme, p.hostname, p.port or (443 if p.scheme == "https" else 80)


def provider_root(spec: ProviderSpec, options: Mapping[str, Any]) -> str:
    root = spec.base_url
    if root is None:
        root = options.get("endpoint_url")
        if not root:
            raise CapabilityUnavailableError("This access route requires an operator-configured endpoint or external application.")
    elif options.get("endpoint_url"):
        raise InvalidInputError("Built-in provider destinations are fixed; register a custom provider for another destination.")
    for name in spec.required_options:
        value = options.get(name)
        if value is None or value == "":
            raise InvalidInputError("Provider configuration requires option " + name + ".")
        if "{" + name + "}" in root:
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
                raise InvalidInputError("Invalid provider URL configuration value.")
            root = root.replace("{" + name + "}", value)
    if "{" in root or "}" in root:
        raise InvalidInputError("Unresolved provider URL configuration.")
    return checked_url(root, loopback=spec.base_url is None or spec.access in {"local", "bridge"}).rstrip("/")


def endpoint_url(spec: ProviderSpec, options: Mapping[str, Any], path: str) -> str:
    root = provider_root(spec, options)
    if path.startswith(("https://", "http://")):
        target = checked_url(path, loopback=spec.base_url is None or spec.access in {"local", "bridge"})
    else:
        if not path.startswith("/") or path.startswith("//"):
            raise InvalidInputError("Provider paths must be absolute API paths.")
        target = checked_url(root + path, loopback=spec.base_url is None or spec.access in {"local", "bridge"})
    if _origin(target) != _origin(root):
        host = urlsplit(target).hostname
        if host not in spec.allowed_hosts or urlsplit(target).scheme != "https" or (urlsplit(target).port or 443) != 443:
            raise ScopeDeniedError("Provider response attempted to leave its approved API origin.")
    else:
        base_path = urlsplit(root).path.rstrip("/")
        target_path = urlsplit(target).path
        if base_path and target_path != base_path and not target_path.startswith(base_path + "/"):
            raise ScopeDeniedError("Provider response attempted to leave its approved API root.")
    return target


def _contains(value: Any, secret: str) -> bool:
    patterns = CaptureRedactor((secret,)).patterns
    def scan(item: Any) -> bool:
        if isinstance(item, str):
            item = item.encode("utf-8")
        if isinstance(item, bytes):
            return any(pattern in item for pattern in patterns)
        if isinstance(item, dict):
            return any(scan(k) or scan(v) for k, v in item.items())
        if isinstance(item, (list, tuple)):
            return any(scan(v) for v in item)
        return False
    return scan(value)


def redact(value: Any, secret: str | None) -> Any:
    if not secret:
        return value
    protector = CaptureRedactor((secret,))
    def clean(item: Any) -> Any:
        if isinstance(item, str):
            return protector.redact_bytes(item.encode("utf-8")).decode("utf-8")
        if isinstance(item, dict):
            return {clean(k): clean(v) for k, v in item.items()}
        if isinstance(item, list):
            return [clean(v) for v in item]
        if isinstance(item, bytes) and any(pattern in item for pattern in protector.patterns):
            raise ProviderAPIError("credential_in_provider_output", dispatched=True)
        return item
    return clean(value)


def _header(value: str) -> str:
    if not isinstance(value, str) or len(value) > 8192 or any(ord(c) < 32 or ord(c) > 126 for c in value):
        raise InvalidInputError("Invalid HTTP header value.")
    return value


def _form_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class WireResponse:
    body: Any
    headers: Mapping[str, str]
    content_type: str
    status_code: int


class UniversalTransport:
    def __init__(self, secret_resolver: Callable[[str], str | None] | None = None, *, client: httpx.Client | None = None):
        self._resolver = secret_resolver
        self._owned = client is None
        self._client = client or httpx.Client(trust_env=False, follow_redirects=False,
            transport=httpx.HTTPTransport(retries=0, trust_env=False))

    def close(self) -> None:
        if self._owned:
            self._client.close()

    def _key(self, spec: ProviderSpec) -> str | None:
        if self._resolver is not None:
            value = self._resolver(spec.credential_ref)
        else:
            value = os.environ.get(spec.credential_env) if spec.credential_env else None
        if not value and spec.auth_optional:
            return None
        if not value:
            raise CapabilityUnavailableError("Configure the provider credential or its documented OAuth access token.")
        return valid_api_key(value)

    def send(self, spec: ProviderSpec, options: Mapping[str, Any], prepared: PreparedRequest, *,
             timeout: float = 120, max_bytes: int = 16 * 1024 * 1024) -> WireResponse:
        # All URL/header validation happens before the credential is retrieved.
        url = endpoint_url(spec, options, prepared.path)
        headers = {"Accept": "application/json", "User-Agent": "FlowProviders/0.2"}
        for name, value in prepared.headers.items():
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9-]+", name):
                raise InvalidInputError("Invalid HTTP header name.")
            if name.lower() in {"authorization", "cookie", "host", "proxy-authorization", spec.auth_header.lower()}:
                raise ScopeDeniedError("An adapter cannot override the provider authentication boundary.")
            headers[name] = _header(value)
        key = self._key(spec)
        if key:
            if any(_contains(v, key) for v in (url, prepared.json, prepared.params, prepared.content, prepared.headers,
                   {n: f.content for n, f in prepared.files.items()})):
                raise ScopeDeniedError("Provider credentials must not occur in inference inputs or destinations.")
            headers[spec.auth_header] = _header(spec.auth_prefix + key)
        kwargs: dict[str, Any] = {"headers": headers, "params": prepared.params}
        if prepared.files:
            kwargs["files"] = {name: (f.filename, f.content, f.mime_type) for name, f in prepared.files.items()}
            if prepared.json is not None:
                if not isinstance(prepared.json, dict):
                    raise InvalidInputError("Multipart fields must be an object.")
                kwargs["data"] = {name: _form_value(value) for name, value in prepared.json.items()}
        elif prepared.content is not None:
            kwargs["content"] = prepared.content
        elif prepared.json is not None:
            kwargs["json"] = prepared.json
        request = httpx.Request(prepared.method, url, **kwargs)
        request.extensions["timeout"] = {k: timeout for k in ("connect", "read", "write", "pool")}
        response = self._read(request, timeout=timeout, max_bytes=max_bytes)
        data, safe_headers, content_type, status = response
        if not data:
            body: Any = None
        elif prepared.response_format in {"text", "sse"} or content_type == "text/event-stream":
            try:
                body = data.decode("utf-8")
            except UnicodeError:
                raise ProviderAPIError("invalid_provider_utf8", dispatched=True) from None
        elif prepared.response_format == "binary" or (not content_type.endswith("json") and not content_type.endswith("+json") and content_type.startswith(("image/", "audio/", "video/"))):
            body = data
        else:
            try:
                body = parse_json(data.decode("utf-8"))
            except (UnicodeError, ValueError, TypeError):
                raise ProviderAPIError("invalid_provider_json", dispatched=True) from None
        return WireResponse(redact(body, key), redact(safe_headers, key), content_type, status)

    def _read(self, request: httpx.Request, *, timeout: float, max_bytes: int) -> tuple[bytes, dict[str, str], str, int]:
        deadline = time.monotonic() + timeout
        response = None
        try:
            response = self._client.send(request, stream=True, follow_redirects=False, auth=None)
            if not 200 <= response.status_code < 300:
                code = "provider_redirect" if 300 <= response.status_code < 400 else "provider_rate_limit" if response.status_code == 429 else "provider_authentication" if response.status_code in {401, 403} else "provider_http_error"
                error = ProviderAPIError(code, dispatched=True, retryable=response.status_code in {408, 429, 500, 502, 503, 504}, status_code=response.status_code)
                retry_after = response.headers.get("retry-after")
                error.retry_after = retry_after if retry_after and re.fullmatch(r"[0-9]{1,10}", retry_after) else None
                raise error
            chunks: list[bytes] = []
            used = 0
            for chunk in response.iter_bytes():
                used += len(chunk)
                if used > max_bytes:
                    raise ProviderAPIError("provider_response_too_large", dispatched=True)
                if time.monotonic() > deadline:
                    raise ProviderAPIError("provider_timeout", dispatched=True)
                chunks.append(chunk)
            safe_headers = {k: v for k, v in response.headers.items()
                if k in {"retry-after", "mcp-session-id", "mcp-protocol-version", "request-id", "x-request-id"}
                or k.startswith(("x-ratelimit-", "ratelimit-"))}
            safe_headers = {k: v for k, v in safe_headers.items() if len(v) <= 8192}
            return b"".join(chunks), safe_headers, response.headers.get("content-type", "application/json").split(";", 1)[0].lower(), response.status_code
        except httpx.TimeoutException:
            raise ProviderAPIError("provider_timeout", dispatched=True) from None
        except httpx.HTTPError:
            raise ProviderAPIError("provider_transport_error", dispatched=True) from None
        finally:
            if response is not None:
                response.close()

    def download(self, artifact: Artifact, destination: str | Path, *, allowed_hosts: tuple[str, ...] = (),
                 authorize_url: Callable[[str], bool] | None = None, max_bytes: int = MAX_TRANSFER_BYTES,
                 timeout: float = 120, overwrite: bool = False) -> Path:
        if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_TRANSFER_BYTES:
            raise InvalidInputError("Invalid artifact byte bound.")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0.1 <= timeout <= 86400:
            raise InvalidInputError("Invalid artifact timeout.")
        if artifact.data is not None:
            data = artifact.data
            if len(data) > max_bytes:
                raise InvalidInputError("Artifact exceeds its byte bound.")
        else:
            url = checked_url(artifact.uri, query=True)
            host = urlsplit(url).hostname
            try:
                address = ipaddress.ip_address(host)
                if not address.is_global:
                    raise ScopeDeniedError("Remote artifacts must not target a private or local IP address.")
            except ValueError:
                pass
            if host not in allowed_hosts and not (authorize_url is not None and authorize_url(url) is True):
                raise ScopeDeniedError("Authorize the artifact's exact CDN host before downloading it.")
            request = httpx.Request("GET", url, headers={"User-Agent": "FlowProviders/0.2"})
            request.extensions["timeout"] = {k: timeout for k in ("connect", "read", "write", "pool")}
            data, _, _, _ = self._read(request, timeout=timeout, max_bytes=max_bytes)
        target = Path(destination)
        if not target.parent.is_dir():
            raise InvalidInputError("Artifact destination directory must already exist.")
        if target.exists() and not overwrite:
            raise InvalidInputError("Artifact destination already exists.")
        fd, scratch = allocate_file(target.parent, prefix=".flowproviders-")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
            if overwrite:
                os.replace(scratch, target)
            else:
                # Exclusive create prevents a race from overwriting an existing file.
                os.link(scratch, target)
        finally:
            try:
                os.unlink(scratch)
            except FileNotFoundError:
                pass
        return target
