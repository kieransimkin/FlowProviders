"""Native tool-call request formatting, with host-owned tool schemas and approval."""

from __future__ import annotations

from typing import Any

from .contracts import ProviderRequest
from .errors import ScopeDeniedError
from .protocols import request_body
from .serialization import canonical_json

Row = dict[str, Any]


def tool_request_body(
    request: ProviderRequest, tools: list[Row], pairs: list[tuple[Row, Row]]
) -> tuple[str, bytes]:
    path, body = request_body(request)
    protocol = request.selection.protocol
    tools = [dict(tool) for tool in tools]
    if protocol == "responses":
        body.update(
            tools=[dict(t, type="function", strict=True) for t in tools], tool_choice="required"
        )
        body["input"] = [{"role": "user", "content": request.prompt}]
        for r, _ in pairs:
            body["input"].append(
                dict(
                    type="function_call",
                    call_id=r["id"],
                    name=r["name"],
                    arguments=canonical_json(r["args"]),
                )
            )
        for r, out in pairs:
            body["input"].append(
                dict(type="function_call_output", call_id=r["id"], output=canonical_json(out))
            )
    elif protocol == "chat_completions":
        body.update(
            tools=[dict(type="function", function=dict(t, strict=True)) for t in tools],
            tool_choice="required",
        )
        if pairs:
            calls = [
                dict(
                    type="function",
                    id=r["id"],
                    function=dict(name=r["name"], arguments=canonical_json(r["args"])),
                )
                for r, _ in pairs
            ]
            body["messages"].append(dict(role="assistant", tool_calls=calls))
            body["messages"].extend(
                dict(role="tool", tool_call_id=r["id"], content=canonical_json(out))
                for r, out in pairs
            )
    elif protocol == "messages":
        body.update(
            tools=[dict(name=t["name"], input_schema=t["parameters"]) for t in tools],
            tool_choice={"type": "any"},
        )
        if pairs:
            body["messages"].append(
                dict(
                    role="assistant",
                    content=[
                        dict(type="tool_use", id=r["id"], name=r["name"], input=r["args"])
                        for r, _ in pairs
                    ],
                )
            )
            body["messages"].append(
                dict(
                    role="user",
                    content=[
                        dict(
                            type="tool_result",
                            tool_use_id=r["id"],
                            content=canonical_json(out),
                            is_error="error" in out,
                        )
                        for r, out in pairs
                    ],
                )
            )
    elif protocol == "gemini":
        for t in tools:
            t["parametersJsonSchema"] = t.pop("parameters")
        body.update(
            tools=[{"functionDeclarations": tools}],
            toolConfig={"functionCallingConfig": {"mode": "ANY"}},
        )
        if pairs:
            parts = []
            for r, _ in pairs:
                part: Row = {"functionCall": {"id": r["id"], "name": r["name"], "args": r["args"]}}
                if "signature" in r:
                    part["thoughtSignature"] = r["signature"]
                parts.append(part)
            body["contents"].append(dict(role="model", parts=parts))
            body["contents"].append(
                dict(
                    role="user",
                    parts=[
                        {"functionResponse": dict(id=r["id"], name=r["name"], response=out)}
                        for r, out in pairs
                    ],
                )
            )
    else:
        raise ScopeDeniedError("Unsupported native protocol")
    return path, canonical_json(body).encode()
