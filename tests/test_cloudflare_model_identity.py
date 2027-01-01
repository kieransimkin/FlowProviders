"""Exact canonical Workers AI names remain bounded in hosted requests."""
from __future__ import annotations

import json
from uuid import uuid4

import httpx
import pytest

from flowproviders import (
    CompatibleService,
    HostedProviderClient,
    ProviderCompleted,
    ProviderRequest,
    ProviderSelection,
)
from flowproviders.contracts import model_name
from flowproviders.errors import InvalidInputError

MODEL = "@cf/openai/gpt-oss-120b"
ROOT = "https://api.cloudflare.com/client/v4/accounts/0123456789abcdef0123456789abcdef/ai/v1"
PROVIDER = "compatible-cloudflare"


@pytest.mark.parametrize("value", [
    "@cf", "@cf/", "@cf/author", "@cf//model", "@cf/author/../model",
    "@cf/author/model/other", "@cf/author/model?billing=paid",
    "@cf/author/model#fragment", "@evil/author/model", "@cf/author/model%2Fother",
    "@cf/author/" + "x" * 250,
])
def test_invalid_cloudflare_model_namespace(value):
    with pytest.raises(InvalidInputError):
        model_name(value)


def test_cloudflare_exact_model_identity_on_wire():
    calls = []
    def handler(request):
        calls.append(request)
        assert str(request.url) == ROOT + "/chat/completions"
        assert json.loads(request.content)["model"] == MODEL
        assert json.loads(request.content)["max_tokens"] == 128
        assert request.headers["authorization"] == "Bearer test-credential"
        return httpx.Response(200, json={
            "id": "mock-call",
            "model": MODEL,
            "choices": [{"message": {"content": "2"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        })
    client = HostedProviderClient(
        lambda ref: "test-credential",
        authorize=lambda request: None,
        compatible_service=lambda ident: CompatibleService(PROVIDER, ROOT, "max_tokens"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        request = ProviderRequest(ProviderSelection(PROVIDER, MODEL, "chat_completions"),
            prompt="Synthetic math", max_output_tokens=128, timeout_seconds=90)
        terminal = [event for event in client.stream(request, uuid4()) if isinstance(event, ProviderCompleted)]
    finally:
        client.close()
    assert len(calls) == 1
    assert len(terminal) == 1 and terminal[0].model == MODEL
    assert terminal[0].usage.total_tokens == 11


def test_normal_names_and_non_text_boundary_preserved():
    assert model_name("nvidia/model:free") == "nvidia/model:free"
    assert model_name("@cf/qwen/qwen3.8-27b") == "@cf/qwen/qwen3.8-27b"
    with pytest.raises(InvalidInputError):
        ProviderSelection(PROVIDER, "@cf/openai/whisper-large-v3", "chat_completions")
