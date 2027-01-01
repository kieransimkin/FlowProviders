"""A bounded compatible request must not fail at the streaming idle cap."""

from __future__ import annotations

import json
from uuid import uuid4

import httpx
import pytest

from flowproviders import (
    CompatibleService,
    HostedProviderClient,
    ProviderAPIError,
    ProviderRequest,
    ProviderSelection,
)

COMPATIBLE = "compatible-cloudflare"
ROOT = "https://api.cloudflare.com/client/v4/accounts/0123456789abcdef0123456789abcdef/ai/v1"


@pytest.mark.parametrize(
    "compatible,seconds,expected_read",
    [(True, 90, 90), (True, 15, 15), (False, 90, 30), (False, 15, 15)],
)
def test_read_timeout_respects_nonstreaming_deadline_and_streaming_idle_bound(
    compatible, seconds, expected_read
):
    calls = []

    def handler(request):
        calls.append(request)
        timeout = request.extensions["timeout"]
        assert timeout["read"] == expected_read
        assert timeout["connect"] == min(10, seconds)
        assert timeout["write"] == min(10, seconds)
        assert timeout["pool"] == seconds
        assert json.loads(request.content)["stream"] is (not compatible)
        # A possibly dispatched timeout must be surfaced exactly once, not
        # retried to make a flaky provider appear to succeed.
        raise httpx.ReadTimeout("synthetic provider timeout", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = HostedProviderClient(
            lambda ref: "synthetic-credential",
            authorize=lambda request: None,
            compatible_service=lambda provider: CompatibleService(
                COMPATIBLE, ROOT, "max_tokens"
            ),
            http_client=http,
        )
        try:
            selection = (
                ProviderSelection(
                    COMPATIBLE, "@cf/openai/gpt-oss-120b", "chat_completions"
                )
                if compatible
                else ProviderSelection("openai", "gpt-4o-mini", "chat_completions")
            )
            request = ProviderRequest(
                selection, prompt="Synthetic statement", timeout_seconds=seconds
            )
            with pytest.raises(ProviderAPIError) as caught:
                list(client.stream(request, uuid4()))
            assert caught.value.dispatched is True
            assert len(calls) == 1
        finally:
            client.close()
