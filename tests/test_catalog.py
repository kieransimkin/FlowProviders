"""Regression coverage for honest provider/offer routing and bundled metadata."""

from urllib.parse import urlsplit

import pytest

from flowproviders.catalog import access_routes, get_provider, list_providers
from flowproviders.errors import InvalidInputError


def _offer(name):
    return next(row for row in access_routes() if row["provider"] == name)


def test_all_researched_offers_are_bundled_with_sources_and_integrations():
    rows = access_routes()
    provider_ids = {spec.id for spec in list_providers()}
    assert len(rows) == 109
    assert len({row["route_id"] for row in rows}) == len(rows)
    assert len({row["provider"] for row in rows}) == len(rows)
    assert [row["row_index"] for row in rows] == list(range(1, 110))
    source_fields = {
        "provider", "category", "interface", "mechanism", "allowance", "renewal_or_expiry",
        "model_examples", "constraints", "source_urls", "verification", "checked_date",
    }
    for row in rows:
        assert source_fields <= row.keys()
        assert row["provider"] == row["row_name"]
        assert row["source_urls"]
        assert all(urlsplit(url).scheme == "https" for url in row["source_urls"])
        assert row["checked_date"] == "2026-12-19"
        assert row["verification"] in {"confirmed", "conditional", "unverified"}
        spec = get_provider(row["provider_id"])
        assert spec.id == row["provider_id"]
        assert set(row["operations"]) <= set(spec.operations)
        assert not row["automatically_dispatchable_without_configuration"]
        assert set(row["backing_provider_ids"]) <= provider_ids
        assert set(row["related_paid_api_provider_ids"]) <= provider_ids


@pytest.mark.parametrize("name,api_id", [
    ("ChatGPT", "openai"),
    ("Claude", "anthropic"),
    ("Google Gemini", "gemini"),
    ("Grok", "xai"),
    ("DeepSeek", "deepseek"),
    ("Kimi", "moonshot"),
    ("Perplexity", "perplexity"),
    ("Z.ai Chat", "zai"),
])
def test_free_consumer_offers_do_not_route_to_separately_billed_apis(name, api_id):
    row = _offer(name)
    assert row["provider_id"] != api_id
    manual = get_provider(row["provider_id"])
    assert manual.adapter == "external"
    assert manual.access == "web"
    assert manual.base_url is None
    assert get_provider(api_id).access == "api"
    assert not row["documented_programmatic_access"]


@pytest.mark.parametrize("name", [
    "Hugging Face Inference Providers free-account credits",
    "Mistral free API tier",
    "Together AI zero-spend signup",
    "Pika Free plan",
    "fal daily Seedance offer",
    "Ollama Cloud",
    "Chutes",
    "Google Cloud new-customer credit for Gemini/Vertex",
])
def test_excluded_free_offers_cannot_be_mistaken_for_executable_apis(name):
    row = _offer(name)
    spec = get_provider(row["provider_id"])
    assert row["free_entitlement_scope"] == "none"
    assert spec.access == "unavailable"
    assert spec.adapter == "external"
    assert spec.base_url is None


def test_retired_and_unverified_offers_are_preserved_without_fabricated_endpoints():
    for name in ("GitHub Models", "Gemini Code Assist individual / old Google-login Gemini CLI"):
        row = _offer(name)
        spec = get_provider(row["provider_id"])
        assert spec.adapter == "retired"
        assert spec.access == "retired"
        assert spec.base_url is None
    you = _offer("You.com consumer chat")
    assert you["verification"] == "unverified"
    assert get_provider(you["provider_id"]).access == "unverified"


@pytest.mark.parametrize("name,backend", [
    ("Z.ai Startup Programme", "zai"),
    ("Cohere approved evaluation keys", "cohere"),
    ("Nebius AI Builder Program / Token Factory", "nebius"),
    ("DeepInfra DeepStart / NVIDIA Inception benefit", "deepinfra"),
    ("AI21 evaluation / NVIDIA Inception benefit", "ai21"),
])
def test_grants_alias_real_backends_and_retain_approval_conditions(name, backend):
    row = _offer(name)
    assert row["integration_kind"] == "grant_alias"
    assert row["provider_id"] == backend
    assert backend in row["backing_provider_ids"]
    assert row["free_entitlement_scope"].startswith("approved_")
    assert get_provider(backend).base_url.startswith("https://")


@pytest.mark.parametrize("name,provider_id,hostname", [
    ("Leonardo.Ai", "leonardo-mcp", "mcp.leonardo.ai"),
    ("Recraft", "recraft-mcp", "mcp.recraft.ai"),
    ("Meshy", "meshy-mcp", "mcp.meshy.ai"),
    ("Tripo", "tripo-mcp", "msapi.tripo3d.ai"),
])
def test_free_creative_credits_use_oauth_mcp_not_paid_rest(name, provider_id, hostname):
    row = _offer(name)
    assert row["provider_id"] == provider_id
    spec = get_provider(provider_id)
    assert spec.adapter == "mcp"
    assert spec.operations == ("tool_call",)
    assert urlsplit(spec.base_url).hostname == hostname
    assert spec.credential_env.endswith("_MCP_ACCESS_TOKEN")
    rest = get_provider(provider_id.removesuffix("-mcp"))
    assert rest.adapter == "media"
    assert rest.base_url != spec.base_url
    assert rest.credential_env != spec.credential_env
    assert row["free_entitlement_scope"] == "official_mcp"


def test_moderation_offer_does_not_grant_general_openai_inference():
    row = _offer("OpenAI Moderation")
    assert row["provider_id"] == "openai"
    assert row["operations"] == ["moderation"]
    assert "chat" in get_provider("openai").operations
    assert get_provider("openai").credential_env == "OPENAI_API_KEY"


def test_native_families_do_not_advertise_unimplemented_chat_fallbacks():
    assert get_provider("anthropic").adapter == "anthropic"
    assert get_provider("gemini").adapter == "gemini"
    assert get_provider("cohere").adapter == "cohere"
    assert get_provider("cloudflare").adapter == "cloudflare"
    assert get_provider("reka").adapter == "reka"
    for provider in ("jina", "voyage"):
        assert set(get_provider(provider).operations) == {"embeddings", "rerank"}
        assert "chat" not in get_provider(provider).operations
    assert get_provider("pollinations").adapter == "pollinations"
    assert get_provider("hume").operations == (
        "audio_decisions", "audio_expression_measurement", "image_expression_measurement",
    )
    assert "text_to_speech" not in get_provider("hume").operations


def test_compute_demos_and_local_runtimes_require_explicit_endpoint_setup():
    for name in ("Modal Starter compute", "Oracle Cloud Always Free A1 compute", "Hugging Face Spaces / ZeroGPU", "WebLLM / WebLLM Chat"):
        row = _offer(name)
        spec = get_provider(row["provider_id"])
        assert spec.adapter in {"bridge", "gradio"}
        assert spec.base_url is None
        assert "endpoint_url" in spec.required_options
    assert get_provider("ollama-local").adapter == "ollama"
    assert get_provider("ollama-local").base_url is None
    assert get_provider("ollama-cloud").base_url == "https://ollama.com/v1"
    assert get_provider("cloudflare").required_options == ("account_id",)


def test_native_authentication_headers_are_preserved():
    assert get_provider("anthropic").auth_header == "x-api-key"
    assert get_provider("gemini").auth_header == "x-goog-api-key"
    assert get_provider("elevenlabs").auth_header == "xi-api-key"
    assert get_provider("assemblyai").auth_prefix == ""
    assert get_provider("deepgram").auth_prefix == "Token "
    assert get_provider("fal").auth_prefix == "Key "
    assert get_provider("xiaomi-mimo").auth_header == "api-key"
    assert get_provider("kilo").auth_optional
    assert not get_provider("openai").auth_optional


def test_catalog_is_detached_stable_and_filterable():
    first = access_routes()
    first[0]["source_urls"].append("https://example.invalid/")
    first[0]["provider_id"] = "openai"
    again = access_routes()
    assert again[0]["provider_id"] == "chatgpt"
    assert "https://example.invalid/" not in again[0]["source_urls"]
    providers = list_providers()
    assert tuple(sorted(spec.id for spec in providers)) == tuple(spec.id for spec in providers)
    assert len({spec.id for spec in providers}) == len(providers)
    filtered = list_providers(operation="embeddings", access="api")
    assert filtered
    assert all(spec.access == "api" and "embeddings" in spec.operations for spec in filtered)
    assert list_providers(operation="model_generation") == list_providers(operation="model_3d")
    assert get_provider("nvidia-nim") == get_provider("nvidia")
    assert get_provider("alibaba-model-studio") == get_provider("alibaba")
    with pytest.raises(InvalidInputError):
        get_provider("not-a-provider")
    with pytest.raises(InvalidInputError):
        get_provider(None)
