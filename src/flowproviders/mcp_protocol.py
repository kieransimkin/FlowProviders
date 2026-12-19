"""A bounded, synchronous MCP Streamable HTTP session over an injected sender.

The caller owns HTTP, OAuth, authorization, transfer limits and credential
redaction. This helper implements protocol negotiation, tool discovery and one
tool invocation per call. It never retries or silently recreates a session.

Official contracts:
https://modelcontextprotocol.io/specification/2025-06-18/basic/transports
https://modelcontextprotocol.io/specification/2025-06-18/basic/lifecycle
https://modelcontextprotocol.io/specification/2025-06-18/server/tools
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from threading import RLock
from typing import Any

from .errors import (
    CapabilityUnavailableError, DomainError, IndeterminateExecutionError,
    InvalidInputError, SchemaViolationError, StateMismatchError, ToolFailureError,
)
from .general_adapters import extract_artifacts
from .universal_types import Artifact, InferenceRequest, InferenceResult, PreparedRequest, ProviderSpec, json_copy

MCP_PROTOCOL_VERSION = "2025-06-18"
MAX_MCP_PAGES = 20
MAX_MCP_TOOLS = 1000
MAX_MCP_MESSAGES = 1024
MAX_MCP_BYTES = 16 * 1024 * 1024
MAX_MCP_CONTENT_ITEMS = 256

SendResponse = tuple[Any, Mapping[str, str], str]
Send = Callable[[PreparedRequest], SendResponse]


def _safe_response(value: Any, limit: int) -> Any:
    try:
        return json_copy(value, limit=limit)
    except InvalidInputError:
        raise SchemaViolationError("MCP returned invalid or oversized JSON data.") from None


def _loads(text: str, limit: int) -> Any:
    def no_constant(_: str) -> Any:
        raise ValueError

    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError
            result[key] = value
        return result

    try:
        if len(text.encode("utf-8")) > limit:
            raise ValueError
        value = json.loads(text, parse_constant=no_constant, object_pairs_hook=unique_keys)
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise SchemaViolationError("MCP returned malformed or oversized JSON.") from None
    return _safe_response(value, limit)


def _text(body: Any, limit: int) -> str:
    if isinstance(body, bytes):
        if len(body) > limit:
            raise SchemaViolationError("MCP response exceeds its byte bound.")
        try:
            return body.decode("utf-8")
        except UnicodeError:
            raise SchemaViolationError("MCP responses must be UTF-8.") from None
    if isinstance(body, str):
        try:
            if len(body.encode("utf-8")) > limit:
                raise SchemaViolationError("MCP response exceeds its byte bound.")
        except UnicodeError:
            raise SchemaViolationError("MCP responses must be UTF-8.") from None
        return body
    raise SchemaViolationError("MCP returned an unexpected response representation.")


def _messages(body: Any, content_type: str, limit: int) -> list[dict[str, Any]]:
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type == "application/json":
        value = _safe_response(body, limit) if isinstance(body, dict) else _loads(_text(body, limit), limit)
        if not isinstance(value, dict):
            raise SchemaViolationError("MCP responses must contain a single JSON-RPC object.")
        return [value]
    if media_type != "text/event-stream":
        raise SchemaViolationError("MCP requires an application/json or text/event-stream response.")
    stream = _text(body, limit).removeprefix("\ufeff")
    messages: list[dict[str, Any]] = []
    data: list[str] = []

    def dispatch() -> None:
        if not data:
            return
        if len(messages) >= MAX_MCP_MESSAGES:
            raise SchemaViolationError("MCP stream exceeded its message bound.")
        value = _loads("\n".join(data), limit)
        if not isinstance(value, dict):
            raise SchemaViolationError("MCP SSE messages must be JSON-RPC objects.")
        messages.append(value)
        data.clear()

    # Only CR/LF delimit SSE fields; Unicode line separators may occur inside
    # valid JSON string values. Retry hints never authorize resubmission.
    for line in stream.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not line:
            dispatch()
        elif line.startswith(":"):
            continue
        else:
            field, separator, value = line.partition(":")
            if field == "data":
                if separator and value.startswith(" "):
                    value = value[1:]
                data.append(value)
    dispatch()
    return messages


def _header(headers: Mapping[str, str], name: str) -> str | None:
    values = [value for key, value in headers.items() if isinstance(key, str) and key.lower() == name.lower()]
    if not values:
        return None
    if any(not isinstance(value, str) for value in values) or len(set(values)) != 1:
        raise SchemaViolationError("MCP returned an invalid session header.")
    return values[0]


def _valid_session(value: str) -> None:
    if not value or len(value) > 4096 or any(not 0x21 <= ord(char) <= 0x7E for char in value):
        raise SchemaViolationError("MCP session IDs must be bounded visible ASCII.")


def _valid_name(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 512 and all(ord(char) >= 32 and ord(char) != 127 for char in value)


def _rpc_error(error: Any) -> None:
    # Server error text/data may echo credentials or input. The root transport
    # redacts actual keys; this layer still avoids incorporating remote text in
    # exception messages, logs or diagnostics.
    code = error.get("code") if isinstance(error, dict) else None
    if type(code) is not int or not -(2**53) < code < 2**53:
        raise SchemaViolationError("MCP returned a malformed JSON-RPC error.")
    raise ToolFailureError(f"MCP request failed with JSON-RPC code {code}.")


def _content_artifacts(result: dict[str, Any]) -> tuple[Artifact, ...]:
    content = result.get("content", [])
    if not isinstance(content, list) or len(content) > MAX_MCP_CONTENT_ITEMS:
        raise SchemaViolationError("MCP tool content must be a bounded array.")
    if "structuredContent" in result and not isinstance(result["structuredContent"], dict):
        raise SchemaViolationError("MCP structuredContent must be an object.")
    found: list[Artifact] = []
    for block in content:
        if not isinstance(block, dict) or not isinstance(block.get("type"), str):
            raise SchemaViolationError("MCP returned an invalid content block.")
        kind = block["type"]
        if kind in {"image", "audio"}:
            encoded, mime = block.get("data"), block.get("mimeType")
            if not isinstance(encoded, str) or not isinstance(mime, str) or not re.fullmatch(r"[\w.+-]+/[\w.+-]+", mime):
                raise SchemaViolationError("MCP inline media requires base64 data and a media type.")
            artifacts = extract_artifacts({"inlineData": {"data": encoded, "mimeType": mime}}, kind=kind)
            if not artifacts:
                raise SchemaViolationError("MCP inline media contains invalid base64 data.")
            found.extend(artifacts)
        elif kind in {"resource_link", "resource"}:
            resource = block if kind == "resource_link" else block.get("resource")
            if not isinstance(resource, dict):
                raise SchemaViolationError("MCP embedded resource must be an object.")
            uri = resource.get("uri")
            if not isinstance(uri, str) or not uri or len(uri) > 65536 or any(ord(c) < 32 or ord(c) == 127 for c in uri):
                raise SchemaViolationError("MCP resource requires a bounded URI.")
            mime = resource.get("mimeType")
            if mime is not None and (not isinstance(mime, str) or not re.fullmatch(r"[\w.+-]+/[\w.+-]+", mime)):
                raise SchemaViolationError("MCP resource returned an invalid media type.")
            artifact_kind = mime.split("/", 1)[0] if isinstance(mime, str) and mime.startswith(("image/", "audio/", "video/")) else "file"
            if "blob" in resource:
                encoded = resource["blob"]
                if not isinstance(encoded, str):
                    raise SchemaViolationError("MCP resource blob must be base64 text.")
                artifacts = extract_artifacts({"inlineData": {"data": encoded, "mimeType": mime or "application/octet-stream"}}, kind=artifact_kind)
                if not artifacts:
                    raise SchemaViolationError("MCP resource blob contains invalid base64 data.")
                found.extend(Artifact(uri=uri, data=a.data, mime_type=a.mime_type, kind=a.kind) for a in artifacts)
            elif "text" in resource:
                if not isinstance(resource["text"], str):
                    raise SchemaViolationError("MCP embedded resource text must be a string.")
                found.append(Artifact(uri=uri, data=resource["text"].encode("utf-8"), mime_type=mime or "text/plain", kind=artifact_kind))
            else:
                # Non-HTTP MCP resource schemes remain references. The network
                # transport must never fetch them as arbitrary local files.
                artifacts = extract_artifacts({"uri": uri, "mimeType": mime}, kind=artifact_kind)
                found.extend(artifacts or (Artifact(uri=uri, mime_type=mime, kind=artifact_kind),))
        elif kind == "text":
            if not isinstance(block.get("text"), str):
                raise SchemaViolationError("MCP text content must contain a string.")
        # Unknown future block types are preserved in raw output, not executed.
    found.extend(extract_artifacts(result.get("structuredContent")))
    unique: list[Artifact] = []
    seen: set[tuple[str | None, bytes | None]] = set()
    for artifact in found:
        marker = (artifact.uri, artifact.data)
        if marker not in seen:
            unique.append(artifact)
            seen.add(marker)
    return tuple(unique)


class MCPProtocol:
    """One exact-endpoint MCP session; authentication stays in ``send``.

    ``send`` returns ``(body, response_headers, content_type)``. It may return a
    parsed JSON object or UTF-8 bytes/text, and ``None`` for an accepted empty
    notification response. It must enforce HTTP status and transfer limits.
    A new instance is required after failed initialization or session expiry;
    this helper never retries a tool call whose outcome could be ambiguous.
    """

    def __init__(self, send: Send, spec: ProviderSpec) -> None:
        if not callable(send) or not isinstance(spec.base_url, str) or not spec.base_url:
            raise InvalidInputError("MCP requires a sender and an explicit endpoint.")
        if spec.adapter != "mcp":
            raise InvalidInputError("MCPProtocol requires an MCP provider specification.")
        self._send = send
        self._spec = spec
        self._lock = RLock()
        self._sequence = 0
        self._session_id: str | None = None
        self._version = MCP_PROTOCOL_VERSION
        self._attempted = False
        self._initialized = False
        self._capabilities: dict[str, Any] = {}

    def _prepared(self, message: dict[str, Any]) -> PreparedRequest:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": self._version,
        }
        if self._session_id is not None:
            headers["Mcp-Session-Id"] = self._session_id
        return PreparedRequest("POST", self._spec.base_url, json=message, headers=headers, response_format="text")

    def _exchange(self, message: dict[str, Any]) -> SendResponse:
        try:
            result = self._send(self._prepared(message))
        except DomainError:
            raise
        except Exception:
            raise IndeterminateExecutionError("MCP transport failed; no automatic retry was attempted.") from None
        if not isinstance(result, tuple) or len(result) != 3 or not isinstance(result[1], Mapping) or not isinstance(result[2], str):
            raise SchemaViolationError("MCP sender must return body, headers and content type.")
        if self._session_id is not None:
            session = _header(result[1], "Mcp-Session-Id")
            if session is not None and session != self._session_id:
                raise SchemaViolationError("MCP server changed the session identifier unexpectedly.")
        return result

    def _notification(self, message: dict[str, Any]) -> None:
        body, _, content_type = self._exchange(message)
        if body is None or body == b"" or body == "":
            return
        # Accepted notifications/responses have no response body. Surface
        # protocol failures safely instead of interpreting them as tool output.
        messages = _messages(body, content_type, MAX_MCP_BYTES)
        if len(messages) == 1 and "error" in messages[0]:
            _rpc_error(messages[0]["error"])
        raise SchemaViolationError("MCP notification acknowledgement must have an empty body.")

    def _rpc(self, method: str, params: dict[str, Any] | None = None, *, limit: int = MAX_MCP_BYTES) -> tuple[dict[str, Any], Mapping[str, str]]:
        self._sequence += 1
        request_id = self._sequence
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = json_copy(params)
        body, headers, content_type = self._exchange(message)
        response: dict[str, Any] | None = None
        for entry in _messages(body, content_type, limit):
            if entry.get("jsonrpc") != "2.0":
                raise SchemaViolationError("MCP returned an invalid JSON-RPC version.")
            if "method" in entry:
                if not isinstance(entry["method"], str):
                    raise SchemaViolationError("MCP returned an invalid server message.")
                if "id" not in entry:
                    continue  # Progress/logging/list changes are untrusted data.
                if entry["method"] != "ping":
                    raise CapabilityUnavailableError("This MCP client does not support server-initiated interactive requests.")
                server_id = entry["id"]
                if type(server_id) not in (int, str):
                    raise SchemaViolationError("MCP server request has an invalid identifier.")
                self._notification({"jsonrpc": "2.0", "id": server_id, "result": {}})
                continue
            if type(entry.get("id")) is not int or entry["id"] != request_id:
                raise SchemaViolationError("MCP response identifier does not match its request.")
            if response is not None or ("result" in entry) == ("error" in entry):
                raise SchemaViolationError("MCP returned duplicate or malformed responses.")
            if "error" in entry:
                _rpc_error(entry["error"])
            if not isinstance(entry["result"], dict):
                raise SchemaViolationError("MCP result must be an object.")
            response = entry["result"]
        if response is None:
            raise IndeterminateExecutionError("MCP stream ended without its response; no automatic retry was attempted.")
        return response, headers

    def _ensure_ready(self) -> None:
        if self._initialized:
            return
        if self._attempted:
            raise StateMismatchError("MCP initialization already failed; create a new explicitly authorized session.")
        self._attempted = True
        result, headers = self._rpc("initialize", {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "FlowProviders", "version": "0.1.0"},
        })
        if result.get("protocolVersion") != MCP_PROTOCOL_VERSION:
            raise CapabilityUnavailableError("The MCP server selected an unsupported protocol version.")
        capabilities = result.get("capabilities")
        if not isinstance(capabilities, dict) or "tools" not in capabilities or not isinstance(capabilities["tools"], dict):
            raise CapabilityUnavailableError("The MCP server did not negotiate the tools capability.")
        session = _header(headers, "Mcp-Session-Id")
        if session is not None:
            _valid_session(session)
            self._session_id = session
        self._capabilities = capabilities
        self._notification({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._initialized = True

    def list_tools(self) -> list[dict[str, Any]]:
        """Discover tools with bounded pagination, preserving native schemas."""
        with self._lock:
            self._ensure_ready()
            tools: list[dict[str, Any]] = []
            cursor: str | None = None
            seen: set[str] = set()
            for _ in range(MAX_MCP_PAGES):
                result, _ = self._rpc("tools/list", {"cursor": cursor} if cursor is not None else {})
                page = result.get("tools")
                if not isinstance(page, list) or len(tools) + len(page) > MAX_MCP_TOOLS:
                    raise SchemaViolationError("MCP tool listing exceeded its bound or returned an invalid page.")
                for tool in page:
                    if not isinstance(tool, dict) or not _valid_name(tool.get("name")) or not isinstance(tool.get("inputSchema"), dict):
                        raise SchemaViolationError("MCP returned an invalid tool definition.")
                tools.extend(page)
                cursor = result.get("nextCursor")
                if cursor is None:
                    return tools
                if not isinstance(cursor, str) or not cursor or len(cursor) > 4096 or cursor in seen:
                    raise SchemaViolationError("MCP returned an invalid or repeated pagination cursor.")
                seen.add(cursor)
            raise SchemaViolationError("MCP tool listing exceeded its page bound.")

    def call_tool(self, request: InferenceRequest) -> InferenceResult:
        """Invoke an already-authorized tool exactly once; no automatic retries."""
        if request.provider != self._spec.id or request.operation != "tool_call":
            raise InvalidInputError("MCP tool requests must match their provider and tool_call operation.")
        if request.files:
            raise InvalidInputError("MCP tools take JSON arguments; use the server's documented file reference format.")
        payload = request.payload()
        if set(payload) - {"name", "arguments", "_meta"} or not _valid_name(payload.get("name")):
            raise InvalidInputError("MCP tool inputs require a bounded name and arguments object.")
        if "arguments" in payload and not isinstance(payload["arguments"], dict):
            raise InvalidInputError("MCP tool arguments must be an object.")
        if "_meta" in payload and not isinstance(payload["_meta"], dict):
            raise InvalidInputError("MCP tool metadata must be an object.")
        payload.setdefault("arguments", {})
        with self._lock:
            self._ensure_ready()
            result, _ = self._rpc("tools/call", payload, limit=request.max_response_bytes)
        if "content" not in result and "structuredContent" not in result:
            raise SchemaViolationError("MCP tool result omitted its content.")
        if "isError" in result and type(result["isError"]) is not bool:
            raise SchemaViolationError("MCP tool isError must be a boolean.")
        artifacts = _content_artifacts(result)
        return InferenceResult(
            provider=request.provider, operation=request.operation, model=request.model,
            status="failed" if result.get("isError") else "succeeded", output=result,
            artifacts=artifacts,
            metadata={"tool_name": payload["name"], "protocol_version": self._version},
        )
