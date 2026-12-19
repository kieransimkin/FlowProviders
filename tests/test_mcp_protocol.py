"""MCP Streamable HTTP lifecycle and tool contracts through callback mocks.

Fixtures follow the 2025-06-18 lifecycle, transports and server/tools specs.
No sockets, credentials, remote tools or model inference are used.
"""

import base64
import json

import pytest

from flowproviders.errors import (
    CapabilityUnavailableError, DomainError, IndeterminateExecutionError,
    InvalidInputError, SchemaViolationError, ToolFailureError,
)
from flowproviders.mcp_protocol import MAX_MCP_PAGES, MAX_MCP_TOOLS, MCPProtocol
from flowproviders.universal_types import InferenceRequest, InputFile, ProviderSpec


ENDPOINT = "https://server.example/custom/mcp"
SPEC = ProviderSpec("mcp-example", "Example MCP", "mcp", ENDPOINT, ("tool_call",))
INITIALIZED = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
               "serverInfo": {"name": "fixture", "version": "1"}}


def tool(name="echo"):
    return {"name": name, "description": "Fixture", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}


def request(**kwargs):
    values = {"provider": SPEC.id, "operation": "tool_call", "inputs": {"name": "echo", "arguments": {"text": "Hello"}}}
    values.update(kwargs)
    return InferenceRequest(**values)


def reply(prepared, result, *, mode="dict", headers=None):
    value = {"jsonrpc": "2.0", "id": prepared.json["id"], "result": result}
    if mode == "dict":
        return value, headers or {}, "application/json"
    text = json.dumps(value, ensure_ascii=False)
    if mode == "bytes":
        return text.encode(), headers or {}, "application/json; charset=utf-8"
    if mode == "text":
        return text, headers or {}, "application/json"
    return "event: message\ndata: " + text + "\n\n", headers or {}, "text/event-stream"


class Server:
    def __init__(self, handler=None, *, initialization=None, headers=None, notification_body=None):
        self.calls = []
        self.handler = handler or (lambda prepared: reply(prepared, {"tools": [tool()]}))
        self.initialization = INITIALIZED if initialization is None else initialization
        self.headers = headers or {}
        self.notification_body = notification_body

    def __call__(self, prepared):
        self.calls.append(prepared)
        method = prepared.json.get("method")
        if method == "initialize":
            return reply(prepared, self.initialization, headers=self.headers)
        if method == "notifications/initialized":
            return self.notification_body, {}, "application/json"
        return self.handler(prepared)


def test_mcp_negotiates_once_preserves_session_and_uses_exact_endpoint():
    def handler(prepared):
        if prepared.json["method"] == "tools/list":
            return reply(prepared, {"tools": [tool()]})
        return reply(prepared, {"content": [{"type": "text", "text": "Hello"}]})

    server = Server(handler, headers={"mcp-session-id": "session-123"})
    protocol = MCPProtocol(server, SPEC)
    assert protocol.list_tools() == [tool()]
    result = protocol.call_tool(request())
    assert result.output == {"content": [{"type": "text", "text": "Hello"}]}
    assert result.status == "succeeded"
    assert [item.json.get("method") for item in server.calls] == ["initialize", "notifications/initialized", "tools/list", "tools/call"]
    assert server.calls[0].json == {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "FlowProviders", "version": "0.1.0"}},
    }
    assert server.calls[1].json == {"jsonrpc": "2.0", "method": "notifications/initialized"}
    assert server.calls[2].json["id"] == 2 and server.calls[3].json["id"] == 3
    assert server.calls[3].json["params"] == {"name": "echo", "arguments": {"text": "Hello"}}
    for index, prepared in enumerate(server.calls):
        assert prepared.method == "POST" and prepared.path == ENDPOINT
        headers = {key.lower(): value for key, value in prepared.headers.items()}
        assert headers["mcp-protocol-version"] == "2025-06-18"
        assert "application/json" in headers["accept"] and "text/event-stream" in headers["accept"]
        if index:
            assert headers["mcp-session-id"] == "session-123"
        else:
            assert "mcp-session-id" not in headers


@pytest.mark.parametrize("empty", [None, b"", ""])
def test_initialized_notification_accepts_empty_202_representation(empty):
    server = Server(notification_body=empty)
    assert MCPProtocol(server, SPEC).list_tools() == [tool()]
    assert len(server.calls) == 3


@pytest.mark.parametrize("mode", ["dict", "bytes", "text", "sse"])
def test_mcp_accepts_documented_json_or_buffered_sse(mode):
    server = Server(lambda prepared: reply(prepared, {"tools": [tool()]}, mode=mode))
    assert MCPProtocol(server, SPEC).list_tools() == [tool()]


def test_sse_progress_notifications_are_not_tool_results_or_extra_calls():
    def handler(prepared):
        messages = [
            {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progressToken": "token", "progress": 0.5}},
            {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"},
            {"jsonrpc": "2.0", "id": prepared.json["id"], "result": {"content": [{"type": "text", "text": "ready"}]}},
        ]
        return "".join("id: event\nevent: message\ndata: " + json.dumps(value) + "\n\n" for value in messages), {}, "text/event-stream"

    server = Server(handler)
    result = MCPProtocol(server, SPEC).call_tool(request())
    assert result.status == "succeeded" and result.output["content"][0]["text"] == "ready"
    assert len(server.calls) == 3


def test_sse_unicode_line_separator_inside_json_is_not_an_sse_delimiter():
    server = Server(lambda prepared: reply(prepared, {"content": [{"type": "text", "text": "left\u2028right"}]}, mode="sse"))
    result = MCPProtocol(server, SPEC).call_tool(request())
    assert result.output["content"][0]["text"] == "left\u2028right"


def test_tool_result_preserves_native_blocks_and_exposes_media_resources():
    native = {"content": [
        {"type": "text", "text": "Result"},
        {"type": "image", "data": base64.b64encode(b"image").decode(), "mimeType": "image/png"},
        {"type": "audio", "data": base64.b64encode(b"audio").decode(), "mimeType": "audio/wav"},
        {"type": "resource_link", "uri": "https://assets.example/model.glb", "name": "model", "mimeType": "model/gltf-binary"},
        {"type": "resource", "resource": {"uri": "file:///remote/note.txt", "mimeType": "text/plain", "text": "server text"}},
    ], "structuredContent": {"image": {"url": "https://assets.example/preview.png"}}, "isError": False}
    server = Server(lambda prepared: reply(prepared, native))
    result = MCPProtocol(server, SPEC).call_tool(request())
    assert result.output == native
    assert {a.data for a in result.artifacts if a.data is not None} >= {b"image", b"audio", b"server text"}
    assert {a.uri for a in result.artifacts if a.uri} >= {"https://assets.example/model.glb", "file:///remote/note.txt", "https://assets.example/preview.png"}
    assert result.metadata["tool_name"] == "echo"
    assert len(server.calls) == 3  # Resource references were not fetched.


def test_tool_error_is_failed_native_result_and_protocol_error_is_sanitized():
    native = {"content": [{"type": "text", "text": "Tool could not finish"}], "isError": True}
    server = Server(lambda prepared: reply(prepared, native))
    result = MCPProtocol(server, SPEC).call_tool(request())
    assert result.status == "failed" and result.output == native
    assert len(server.calls) == 3

    secret = "DO_NOT_EXPOSE_TOKEN_VALUE"
    def rpc_failure(prepared):
        return {"jsonrpc": "2.0", "id": prepared.json["id"], "error": {"code": -32602, "message": secret, "data": {"key": secret}}}, {}, "application/json"
    server = Server(rpc_failure)
    with pytest.raises(ToolFailureError) as error:
        MCPProtocol(server, SPEC).call_tool(request())
    assert "-32602" in str(error.value) and secret not in str(error.value)
    assert len(server.calls) == 3


@pytest.mark.parametrize("bad_request", [
    request(provider="other-provider"), request(operation="text_generation"),
    request(inputs={"name": "", "arguments": {}}), request(inputs={"name": "bad\nname", "arguments": {}}),
    request(inputs={"name": "echo", "arguments": []}), request(inputs={"name": "echo", "arguments": None}),
    request(inputs={"name": "echo", "arguments": {}, "unexpected": True}),
    request(files={"file": InputFile("file.txt", b"bytes", "text/plain")}),
])
def test_invalid_tool_request_is_rejected_before_initialization(bad_request):
    server = Server()
    with pytest.raises(InvalidInputError):
        MCPProtocol(server, SPEC).call_tool(bad_request)
    assert server.calls == []


@pytest.mark.parametrize("session", ["", "space id", "newline\nid", "nonascii-é", "\x7f"])
def test_invalid_session_header_is_rejected_without_further_requests(session):
    server = Server(headers={"Mcp-Session-Id": session})
    protocol = MCPProtocol(server, SPEC)
    with pytest.raises(SchemaViolationError):
        protocol.list_tools()
    assert len(server.calls) == 1
    with pytest.raises(DomainError):
        protocol.list_tools()
    assert len(server.calls) == 1  # Failed initialization is not retried.


@pytest.mark.parametrize("initialization", [
    {**INITIALIZED, "protocolVersion": "1900-01-01"},
    {**INITIALIZED, "capabilities": {}},
    {**INITIALIZED, "capabilities": {"tools": False}},
])
def test_unsupported_version_or_missing_tools_capability_stops_initialization(initialization):
    server = Server(initialization=initialization)
    with pytest.raises(CapabilityUnavailableError):
        MCPProtocol(server, SPEC).list_tools()
    assert [call.json.get("method") for call in server.calls] == ["initialize"]


@pytest.mark.parametrize("bad_body", [
    {"jsonrpc": "2.0", "id": "2", "result": {"tools": []}},
    {"jsonrpc": "1.0", "id": 2, "result": {"tools": []}},
    {"jsonrpc": "2.0", "id": 2, "result": {"tools": []}, "error": {"code": -1}},
    {"jsonrpc": "2.0", "id": 2}, {"jsonrpc": "2.0", "id": 2, "result": []},
    {"jsonrpc": "2.0", "id": 2, "result": {"tools": [], "bad": float("nan")}},
    '{"jsonrpc":"2.0","id":2,"result":{"tools":[],"bad":NaN}}',
    '{"jsonrpc":"2.0","id":2,"id":3,"result":{"tools":[]}}',
    "not-json", b"\xff", None,
])
def test_malformed_or_mismatched_rpc_response_is_not_accepted(bad_body):
    server = Server(lambda _: (bad_body, {}, "application/json"))
    with pytest.raises(DomainError):
        MCPProtocol(server, SPEC).list_tools()
    assert len(server.calls) == 3


def test_notifications_without_matching_response_are_indeterminate_without_retry():
    notice = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}}
    server = Server(lambda _: ("data: " + json.dumps(notice) + "\n\n", {}, "text/event-stream"))
    with pytest.raises(IndeterminateExecutionError):
        MCPProtocol(server, SPEC).call_tool(request())
    assert len(server.calls) == 3


def test_callback_failure_is_sanitized_and_not_automatically_resubmitted():
    def broken(_):
        raise RuntimeError("transport exposed secret-key-value")
    server = Server(broken)
    with pytest.raises(IndeterminateExecutionError) as error:
        MCPProtocol(server, SPEC).call_tool(request())
    assert "secret-key-value" not in str(error.value) and len(server.calls) == 3


def test_server_session_id_cannot_change_during_an_existing_session():
    server = Server(lambda prepared: reply(prepared, {"tools": []}, headers={"Mcp-Session-Id": "different"}), headers={"Mcp-Session-Id": "original"})
    with pytest.raises(SchemaViolationError):
        MCPProtocol(server, SPEC).list_tools()
    assert len(server.calls) == 3


def test_tool_listing_pagination_preserves_schema_and_cursor():
    def handler(prepared):
        cursor = prepared.json.get("params", {}).get("cursor")
        if cursor is None:
            return reply(prepared, {"tools": [tool("first")], "nextCursor": "next-page"})
        assert cursor == "next-page"
        return reply(prepared, {"tools": [tool("second")]})
    server = Server(handler)
    assert MCPProtocol(server, SPEC).list_tools() == [tool("first"), tool("second")]
    assert [call.json["id"] for call in server.calls if "id" in call.json] == [1, 2, 3]


def test_repeated_cursor_stops_pagination():
    server = Server(lambda prepared: reply(prepared, {"tools": [], "nextCursor": "repeated"}))
    with pytest.raises(SchemaViolationError):
        MCPProtocol(server, SPEC).list_tools()
    assert sum(call.json.get("method") == "tools/list" for call in server.calls) == 2


def test_tool_count_and_page_bounds_prevent_unbounded_discovery():
    server = Server(lambda prepared: reply(prepared, {"tools": [tool(f"tool-{i}") for i in range(MAX_MCP_TOOLS + 1)]}))
    with pytest.raises(SchemaViolationError):
        MCPProtocol(server, SPEC).list_tools()
    assert len(server.calls) == 3
    server = Server(lambda prepared: reply(prepared, {"tools": [], "nextCursor": f"page-{prepared.json['id']}"}))
    with pytest.raises(SchemaViolationError):
        MCPProtocol(server, SPEC).list_tools()
    assert sum(call.json.get("method") == "tools/list" for call in server.calls) == MAX_MCP_PAGES


def test_server_ping_gets_empty_result_but_interactive_requests_are_unsupported():
    def handler(prepared):
        if prepared.json.get("method") is None:
            assert prepared.json == {"jsonrpc": "2.0", "id": "server-ping", "result": {}}
            return None, {}, "application/json"
        ping = {"jsonrpc": "2.0", "id": "server-ping", "method": "ping"}
        answer = {"jsonrpc": "2.0", "id": prepared.json["id"], "result": {"tools": []}}
        return "".join("data: " + json.dumps(item) + "\n\n" for item in (ping, answer)), {}, "text/event-stream"
    server = Server(handler)
    assert MCPProtocol(server, SPEC).list_tools() == []
    assert len(server.calls) == 4 and all(call.path == ENDPOINT for call in server.calls)
    server_request = {"jsonrpc": "2.0", "id": "server-request", "method": "sampling/createMessage", "params": {}}
    server = Server(lambda _: ("data: " + json.dumps(server_request) + "\n\n", {}, "text/event-stream"))
    with pytest.raises(CapabilityUnavailableError):
        MCPProtocol(server, SPEC).list_tools()
    assert len(server.calls) == 3


@pytest.mark.parametrize("content", [
    {"content": [{"type": "image", "data": "!bad!", "mimeType": "image/png"}]},
    {"content": [{"type": "text", "text": 123}]},
    {"content": [], "isError": "false"}, {"structuredContent": []}, {},
])
def test_malformed_tool_content_is_not_success(content):
    server = Server(lambda prepared: reply(prepared, content))
    with pytest.raises(SchemaViolationError):
        MCPProtocol(server, SPEC).call_tool(request())
    assert len(server.calls) == 3
