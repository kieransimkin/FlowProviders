"""Audited API destinations and all researched access offers.

A provider specification describes a protocol that this library can prepare. An
access offer describes a particular account, trial, application or grant. The
two are deliberately distinct: a free consumer product does not fund its
vendor's developer API, and a catalogue entry never establishes entitlement.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from importlib.resources import files
from typing import Any

from .errors import InvalidInputError
from .universal_types import ProviderSpec


def _api(
    identifier: str,
    label: str,
    base_url: str,
    operations: tuple[str, ...],
    docs_url: str,
    *,
    adapter: str = "openai",
    credential_env: str | None = None,
    auth_header: str = "Authorization",
    auth_prefix: str = "Bearer ",
    notes: str = "",
    catalog_path: str | None = None,
    auth_optional: bool = False,
    required_options: tuple[str, ...] = (),
    allowed_hosts: tuple[str, ...] = (),
    access: str = "api",
) -> ProviderSpec:
    return ProviderSpec(
        id=identifier, label=label, adapter=adapter, base_url=base_url,
        operations=operations, auth_header=auth_header, auth_prefix=auth_prefix,
        credential_env=credential_env or identifier.upper().replace("-", "_") + "_API_KEY",
        docs_url=docs_url, access=access, notes=notes, catalog_path=catalog_path,
        auth_optional=auth_optional, required_options=required_options, allowed_hosts=allowed_hosts,
    )


# Only documented operations belong here. A provider's marketing list of model
# modalities is not evidence that each operation has an OpenAI-compatible route.
_API_PROVIDERS = (
    _api("openai", "OpenAI API", "https://api.openai.com/v1",
         ("chat", "responses", "embeddings", "moderation", "image_generation", "image_edit", "text_to_speech", "speech_to_text"),
         "https://developers.openai.com/api/reference/", catalog_path="/models",
         notes="ChatGPT Free is separate. Only the moderation offer in this catalogue is zero-priced by default."),
    _api("anthropic", "Anthropic API", "https://api.anthropic.com/v1", ("chat",),
         "https://platform.claude.com/docs/en/api/messages", adapter="anthropic",
         auth_header="x-api-key", auth_prefix="", catalog_path="/models",
         notes="Paid developer API; Claude Free consumer messages are not API credits."),
    _api("gemini", "Google Gemini API", "https://generativelanguage.googleapis.com/v1beta",
         ("chat", "embeddings", "image_generation", "image_edit", "text_to_speech", "speech_to_text", "video_analysis", "ocr"),
         "https://ai.google.dev/api", adapter="gemini", auth_header="x-goog-api-key", auth_prefix="",
         catalog_path="/models", notes="Free eligibility is model-, project- and region-specific; app quotas are separate."),
    _api("xai", "xAI API", "https://api.x.ai/v1", ("chat", "responses", "image_generation", "image_edit"),
         "https://docs.x.ai/developers/api-reference", catalog_path="/models", credential_env="XAI_API_KEY",
         notes="Paid developer API; Grok's consumer Free plan does not grant API credit."),
    _api("evolink", "EvoLink API", "https://direct.evolink.ai/v1", ("chat",),
         "https://docs.evolink.ai/", credential_env="EVOLINK_API_KEY",
         notes="Existing text provider identity retained. Paid API, not a researched free offer."),
    _api("groq", "GroqCloud", "https://api.groq.com/openai/v1",
         ("chat", "speech_to_text", "text_to_speech"), "https://console.groq.com/docs/openai",
         catalog_path="/models", notes="Free rate limits vary by model and organization."),
    _api("openrouter", "OpenRouter", "https://openrouter.ai/api/v1", ("chat", "embeddings"),
         "https://openrouter.ai/docs/api-reference/overview", catalog_path="/models",
         notes="Select eligible zero-priced models explicitly; the full catalogue contains paid models."),
    _api("nvidia", "NVIDIA NIM API Catalog", "https://integrate.api.nvidia.com/v1",
         ("chat", "embeddings"), "https://docs.api.nvidia.com/nim/docs/introduction",
         notes="Only endpoints served at this root are represented; other specialist NIMs use distinct contracts."),
    _api("sambanova", "SambaNova Cloud", "https://api.sambanova.ai/v1", ("chat",),
         "https://docs.sambanova.ai/docs/en/api-reference/overview",
         notes="Free preview/evaluation access; model-specific limits apply."),
    _api("zai", "Z.ai API", "https://api.z.ai/api/paas/v4", ("chat",),
         "https://docs.z.ai/api-reference/introduction", credential_env="ZAI_API_KEY",
         notes="Standard API only. Coding Plan, ZCode, AutoClaw and chat quotas are distinct; only selected Flash models are zero-priced."),
    _api("vercel", "Vercel AI Gateway", "https://ai-gateway.vercel.sh/v1",
         ("chat", "responses", "embeddings", "rerank", "image_generation"),
         "https://vercel.com/docs/ai-gateway/sdks-and-apis/openai-compat", credential_env="AI_GATEWAY_API_KEY",
         catalog_path="/models", notes="Free credits apply to eligible models only; other gateway model routes may be paid."),
    _api("cerebras", "Cerebras Inference", "https://api.cerebras.ai/v1", ("chat",),
         "https://inference-docs.cerebras.ai/api-reference/chat-completions", catalog_path="/models",
         notes="Finite starter credit requires payment-method verification; no recurring free inference assumed."),
    _api("fireworks", "Fireworks AI", "https://api.fireworks.ai/inference/v1", ("chat", "embeddings"),
         "https://docs.fireworks.ai/api-reference/introduction", notes="Initial starter credit is finite; image APIs require their own contracts."),
    _api("nebius", "Nebius Token Factory", "https://api.tokenfactory.nebius.com/v1", ("chat", "embeddings"),
         "https://docs.tokenfactory.nebius.com/api-reference/introduction",
         notes="Builder inference credit is separate from the programme's AI Cloud compute credit."),
    _api("novita", "Novita AI LLM API", "https://api.novita.ai/openai", ("chat",),
         "https://novita.ai/models", notes="Trial credits are account-specific. Other media APIs and sandbox compute have separate contracts."),
    _api("deepinfra", "DeepInfra", "https://api.deepinfra.com/v1/openai", ("chat", "embeddings"),
         "https://deepinfra.com/docs/openai_api", notes="Startup/Inception grants require approval; not an ordinary recurring free account."),
    _api("ai21", "AI21 Studio", "https://api.ai21.com/studio/v1", ("chat",),
         "https://docs.ai21.com/reference/jamba-1-6-api-ref",
         notes="Jamba Chat Completions contract. Evaluation access requires current confirmation/approval."),
    _api("kilo", "Kilo AI Gateway", "https://ai-gateway.kilo.ai/api/v1", ("chat",),
         "https://kilo.ai/docs/gateway/api-reference", catalog_path="/models", auth_optional=True,
         notes="Anonymous requests are accepted only for eligible free models and share IP limits."),
    _api("siliconflow-cn", "SiliconFlow China", "https://api.siliconflow.cn/v1",
         ("chat", "embeddings", "rerank", "image_generation", "text_to_speech", "speech_to_text"),
         "https://docs.siliconflow.cn/en/api-reference/chat-completions/chat-completions",
         notes="China account and identity verification; separate model catalogue and eligibility from international service."),
    _api("siliconflow", "SiliconFlow International", "https://api.siliconflow.com/v1",
         ("chat", "embeddings", "rerank", "image_generation", "text_to_speech", "speech_to_text"),
         "https://docs.siliconflow.com/en/userguide/quickstart",
         notes="International starter credit; the China zero-priced catalogue does not transfer."),
    _api("alibaba", "Alibaba Cloud Model Studio (Singapore)",
         "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", ("chat", "embeddings"),
         "https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope",
         credential_env="DASHSCOPE_API_KEY",
         notes="Existing Singapore domain remains supported; region-bound API key required. Enable Free Quota Only in the account to prevent overage. Native media services are separate."),
    _api("deepseek", "DeepSeek API", "https://api.deepseek.com", ("chat",),
         "https://api-docs.deepseek.com/", catalog_path="/models",
         notes="Paid API; the consumer free chat allowance is separate."),
    _api("moonshot", "Moonshot / Kimi API", "https://api.moonshot.ai/v1", ("chat", "responses"),
         "https://platform.kimi.ai/docs/get-your-api-key",
         notes="International developer API; Kimi's consumer free quota is separate."),
    _api("minimax", "MiniMax API", "https://api.minimax.io/v1", ("chat",),
         "https://platform.minimax.io/docs/api-reference/text-openai-api",
         notes="Developer model API is separate from MiniMax Code/Agent's product credits."),
    _api("perplexity", "Perplexity Orchestrator API", "https://api.perplexity.ai/orchestrator/v1",
         ("chat", "responses", "image_generation"), "https://docs.perplexity.ai/docs/orchestrator/quickstart",
         notes="Paid API credits required for Orchestrator. Consumer free search and any restricted signup credit are separate."),
    _api("mistral", "Mistral API", "https://api.mistral.ai/v1", ("chat", "embeddings", "ocr"),
         "https://docs.mistral.ai/api", catalog_path="/models",
         notes="Developer API requires billing. Free Vibe/Studio access does not include API calls."),
    _api("together", "Together AI", "https://api.together.xyz/v1",
         ("chat", "embeddings", "image_generation", "text_to_speech", "speech_to_text"),
         "https://docs.together.ai/docs/openai-api-compatibility", catalog_path="/models",
         notes="Initial purchase is required; promotional grants alone do not enable zero-spend API access."),
    _api("ollama-cloud", "Ollama Cloud", "https://ollama.com/v1", ("chat", "responses"),
         "https://docs.ollama.com/api/openai-chat-completions", catalog_path="/models",
         credential_env="OLLAMA_API_KEY", notes="Paid cloud inference; local Ollama software is a distinct own-compute route."),
    _api("chutes", "Chutes", "https://llm.chutes.ai/v1", ("chat",),
         "https://chutes.ai/agents/connect/", catalog_path="/models",
         notes="Prepaid inference; no current general recurring free model allowance verified."),
    _api("huggingface", "Hugging Face Inference Providers", "https://router.huggingface.co/v1", ("chat",),
         "https://huggingface.co/docs/inference-providers/en/tasks/chat-completion", credential_env="HF_TOKEN",
         notes="Free accounts currently have no monthly inference credit. Public Spaces/ZeroGPU demos are separate."),
    _api("puter", "Puter user-account API", "https://api.puter.com/puterai/openai/v1", ("chat",),
         "https://developer.puter.com/tutorials/puter-auth-token/", credential_env="PUTER_AUTH_TOKEN",
         notes="Uses the authenticated user's allowance and billing. JS SDK media methods are separate from this Chat Completions root."),
    _api("pollinations", "Pollinations", "https://gen.pollinations.ai", ("chat", "image_generation"),
         "https://gen.pollinations.ai/", adapter="pollinations",
         notes="Free model eligibility requires positive eligible balance; no blanket free frontier access."),
    _api("cohere", "Cohere", "https://api.cohere.com/v2", ("chat", "embeddings", "rerank"),
         "https://docs.cohere.com/v2/reference/about", adapter="cohere",
         notes="Trial-key and approved-evaluation entitlements are separate from production access."),
    _api("cloudflare", "Cloudflare Workers AI", "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai",
         ("chat", "embeddings", "image_generation", "speech_to_text", "text_to_speech"),
         "https://developers.cloudflare.com/workers-ai/get-started/rest-api/", adapter="cloudflare",
         credential_env="CLOUDFLARE_API_TOKEN", required_options=("account_id",),
         notes="Model-specific /run payloads. Free neurons do not cover every frontier model or other Workers service."),
    _api("jina", "Jina AI", "https://api.jina.ai/v1", ("embeddings", "rerank"),
         "https://jina.ai/embeddings/", adapter="jina", notes="Initial shared token grant, with endpoint-specific consumption and limits."),
    _api("voyage", "Voyage AI", "https://api.voyageai.com/v1", ("embeddings", "rerank"),
         "https://docs.voyageai.com/reference/embeddings-api", adapter="voyage",
         notes="Model-specific initial token allocations; batch calls do not use the free-token balance."),
    _api("reka", "Reka Vision API", "https://vision-agent.api.reka.ai",
         ("video_analysis", "video_upload", "video_search"), "https://docs.reka.ai/vision/overview",
         adapter="reka", auth_header="X-Api-Key", auth_prefix="", credential_env="REKA_API_KEY",
         notes="Native Vision upload, search and analysis contracts. Upload does not index a video. The finite indexed-video evaluation allowance is separate from Reka's general chat API."),
)

_MEDIA_OPERATIONS = (
    "image_generation", "image_edit", "image_upscale", "background_removal",
    "video_generation", "model_3d", "audio_generation", "music_generation",
    "text_to_speech", "speech_to_text",
)
_MEDIA_PROVIDERS = (
    _api("fal", "fal API", "https://queue.fal.run", _MEDIA_OPERATIONS,
         "https://docs.fal.ai/model-apis/model-endpoints/queue", adapter="media", auth_prefix="Key ",
         credential_env="FAL_KEY", notes="Paid model API; free browser tools and Agent promotions do not establish API credit."),
    _api("replicate", "Replicate", "https://api.replicate.com/v1", _MEDIA_OPERATIONS,
         "https://replicate.com/docs/reference/http", adapter="media",
         credential_env="REPLICATE_API_TOKEN", notes="Native prediction jobs; selected initial trial runs only when account/model eligibility permits."),
    _api("runway", "Runway API", "https://api.dev.runwayml.com/v1",
         ("image_generation", "video_generation", "image_upscale"), "https://docs.dev.runwayml.com/api/",
         adapter="media", notes="Developer API balance is separate from the researched web-app signup credits."),
    _api("meshy", "Meshy REST API", "https://api.meshy.ai/openapi/v2", ("model_3d",),
         "https://docs.meshy.ai/en/api/developer-platform", adapter="media",
         notes="Paid plan/API key required. Use meshy-mcp for eligible Free web-account credits."),
    _api("tripo", "Tripo REST API", "https://openapi.tripo3d.ai/v3", ("model_3d",),
         "https://platform.tripo3d.ai/docs", adapter="media",
         notes="Developer API balance is separate from Studio credits; use tripo-mcp for the Studio Free allowance."),
    _api("leonardo", "Leonardo REST API", "https://cloud.leonardo.ai/api/rest",
         ("image_generation", "image_edit", "image_upscale", "background_removal", "video_generation", "model_3d", "audio_generation", "music_generation", "text_to_speech"),
         "https://docs.leonardo.ai/docs/getting-started", adapter="media",
         notes="Purchased API credits required; free app tokens work through leonardo-mcp, not this API balance."),
    _api("recraft", "Recraft REST API", "https://external.api.recraft.ai/v1",
         ("image_generation", "image_edit", "image_upscale", "background_removal"),
         "https://www.recraft.ai/docs", adapter="media",
         notes="API units are separately purchased; recraft-mcp uses the Studio plan, including eligible free credits."),
    _api("krea", "Krea API", "https://api.krea.ai", _MEDIA_OPERATIONS,
         "https://docs.krea.ai/", adapter="media",
         notes="Developer/API access must be configured separately; free web compute units are not assumed to fund API calls."),
    _api("firefly", "Adobe Firefly Services API", "https://firefly-api.adobe.io", ("image_generation", "image_edit"),
         "https://developer.adobe.com/firefly-services/docs/firefly-api/", adapter="media",
         credential_env="ADOBE_ACCESS_TOKEN", required_options=("client_id",),
         notes="Developer OAuth access token and x-api-key client ID required; consumer Firefly credits are a separate offer."),
    _api("pixai", "PixAI API", "https://api.pixai.art/v2", ("image_generation",),
         "https://platform.pixai.art/docs", adapter="media",
         notes="API key requires paid membership; daily free web credits are not represented as a free API entitlement."),
    _api("tensorart", "Tensor.Art TAMS API", "https://ap-east-1.tensorart.cloud",
         ("image_generation", "video_generation"), "https://tams.tensor.art/", adapter="media",
         notes="TAMS and consumer Tensor.Art balances are independent and noninterchangeable."),
)

_AUDIO_PROVIDERS = (
    _api("elevenlabs", "ElevenLabs", "https://api.elevenlabs.io",
         ("text_to_speech", "speech_to_text", "audio_generation", "music_generation"),
         "https://elevenlabs.io/docs/api-reference/introduction", adapter="audio",
         auth_header="xi-api-key", auth_prefix="", notes="Free credits have product/model and noncommercial restrictions; Free API excludes Voice Library voices."),
    _api("deepgram", "Deepgram", "https://api.deepgram.com", ("speech_to_text", "text_to_speech"),
         "https://developers.deepgram.com/reference", adapter="audio", auth_prefix="Token ",
         notes="Finite initial credit. Real-time voice-agent WebSocket is a separate protocol, not advertised by this REST adapter."),
    _api("assemblyai", "AssemblyAI transcription", "https://api.assemblyai.com",
         ("audio_upload", "speech_to_text"), "https://www.assemblyai.com/docs/api-reference/overview",
         adapter="audio", auth_prefix="", notes="Initial credit covers eligible audio services; LLM Gateway is excluded."),
    _api("assemblyai-tts", "AssemblyAI speech synthesis", "https://tts.us.assemblyai.com", ("text_to_speech",),
         "https://www.assemblyai.com/docs/api-reference/text-to-speech", adapter="audio",
         auth_prefix="", credential_env="ASSEMBLYAI_API_KEY",
         notes="Separate TTS service; the researched transcription signup offer does not establish a free TTS allowance."),
    _api("hume", "Hume Audio Decisions and Expression Measurement", "https://api.cloud.hume.ai",
         ("audio_decisions", "audio_expression_measurement", "image_expression_measurement"),
         "https://dev.hume.ai/home/billing", adapter="audio", auth_header="X-Hume-Api-Key", auth_prefix="",
         notes="Current native services only. Trial is playground-only; API keys require credit. Former Octave/EVI endpoints are retired."),
    _api("xiaomi-mimo", "Xiaomi MiMo speech API", "https://api.xiaomimimo.com/v1", ("text_to_speech",),
         "https://mimo.mi.com/docs/en-US/price/pay-as-you-go", adapter="audio",
         auth_header="api-key", auth_prefix="", credential_env="MIMO_API_KEY",
         notes="Limited-time speech promotion; language and ASR usage is separately priced."),
)

_MCP_PROVIDERS = tuple(
    _api(identifier + "-mcp", label + " OAuth MCP", base_url, ("tool_call",), docs_url,
         adapter="mcp", access="mcp", credential_env=identifier.upper() + "_MCP_ACCESS_TOKEN",
         notes=note)
    for identifier, label, base_url, docs_url, note in (
        ("recraft", "Recraft", "https://mcp.recraft.ai/mcp", "https://www.recraft.ai/mcp",
         "Official OAuth MCP uses the Studio plan's credits, including Free; developer API units are separate."),
        ("meshy", "Meshy", "https://mcp.meshy.ai/mcp", "https://docs.meshy.ai/en/api/remote-mcp",
         "Official OAuth MCP works on any plan; web credits and download limits apply. API-key REST requires paid access."),
        ("tripo", "Tripo Studio", "https://msapi.tripo3d.ai/mcp",
         "https://www.tripo3d.ai/help/mcp/how-do-credits-work-with-tripo-studio-mcp",
         "Free Studio account credits are usable; developer CLI/API balances are separate. Retries consume credits."),
        ("leonardo", "Leonardo", "https://mcp.leonardo.ai/v2/mcp", "https://leonardo.ai/leonardo-mcp",
         "Uses the same account tokens; free Auto selection differs from paid model selection and paid Agent access."),
        ("ideogram", "Ideogram", "https://mcp.ideogram.ai/mcp", "https://docs.ideogram.ai/create/ai-assistants",
         "Official workspace OAuth MCP. Free legacy/badge credit eligibility for MCP spending still requires verification; new ordinary accounts get no free credits."),
    )
)

_BRIDGE_PROVIDERS = (
    ProviderSpec(
        id="ollama-local", label="Ollama local runtime", adapter="ollama", base_url=None,
        operations=("chat", "embeddings"), access="local", auth_optional=True,
        required_options=("endpoint_url",), docs_url="https://docs.ollama.com/api",
        notes="User-managed runtime and downloaded weights on own compute. Explicit endpoint configuration required; legacy ollama identity is unchanged.",
    ),
    ProviderSpec(
        id="nebius-ai-cloud", label="Nebius AI Cloud deployed-model bridge", adapter="bridge", base_url=None,
        operations=("tool_call",), access="compute", auth_optional=True,
        required_options=("endpoint_url",), docs_url="https://docs.nebius.com/compute",
        notes="User-configured model deployment on AI Cloud compute, with a separate balance from Token Factory. No VM or endpoint is provisioned by this catalogue.",
    ),
    ProviderSpec(
        id="google-cloud", label="Google Cloud deployed-model bridge", adapter="bridge", base_url=None,
        operations=("tool_call",), access="compute", auth_optional=True,
        required_options=("endpoint_url",), docs_url="https://docs.cloud.google.com/free/docs/free-cloud-features",
        notes="User-configured eligible self-managed compute. General trial credit is not a blanket Gemini, Vertex or partner-model entitlement.",
    ),
)

_ALIASES = {
    "nvidia-nim": "nvidia", "cloudflare-workers-ai": "cloudflare",
    "vercel-ai-gateway": "vercel", "nebius-token-factory": "nebius",
    "alibaba-model-studio": "alibaba", "huggingface-inference": "huggingface",
    "reka-vision": "reka", "mimo": "xiaomi-mimo",
}


@lru_cache(maxsize=1)
def _route_records() -> tuple[dict[str, Any], ...]:
    resource = files("flowproviders").joinpath("data", "access_routes.json")
    value = json.loads(resource.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise InvalidInputError("Bundled access routes are invalid.")
    return tuple(value)


def access_routes() -> tuple[dict[str, Any], ...]:
    """Return detached copies of every researched offer, including exclusions.

    ``provider_id`` names the integration to configure, while ``operations``
    limits the researched offer's scope. It is not an account authorization or
    a promise that a live model is free. Read ``free_entitlement_scope``,
    ``verification``, ``constraints`` and ``integration_notes`` before routing.
    """
    return copy.deepcopy(_route_records())


@lru_cache(maxsize=1)
def _providers() -> dict[str, ProviderSpec]:
    specs = (*_API_PROVIDERS, *_MEDIA_PROVIDERS, *_AUDIO_PROVIDERS, *_MCP_PROVIDERS, *_BRIDGE_PROVIDERS)
    result = {spec.id: spec for spec in specs}
    if len(result) != len(specs):
        raise InvalidInputError("Duplicate bundled provider identity.")
    for row in _route_records():
        identifier = row["provider_id"]
        if identifier in result:
            continue
        # Missing API definitions must fail closed, never manufacture an HTTP
        # endpoint from a provider's website or a research link.
        adapter = row["catalog_adapter"]
        if adapter not in {"external", "retired", "gradio", "bridge"}:
            raise InvalidInputError("An access route references an unregistered API provider.")
        result[identifier] = ProviderSpec(
            id=identifier, label=row["provider"], adapter=adapter, base_url=None,
            operations=tuple(row["operations"]), access=row["catalog_access"],
            docs_url=row["access_url"], notes=row["integration_notes"],
            auth_optional=adapter in {"gradio", "bridge"},
            credential_env="HF_TOKEN" if adapter == "gradio" else None,
            required_options=("endpoint_url",) if adapter in {"gradio", "bridge"} else (),
        )
    return result


def get_provider(identifier: str) -> ProviderSpec:
    """Look up a canonical provider or documented alias without network I/O."""
    if not isinstance(identifier, str):
        raise InvalidInputError("A provider identity is required.")
    canonical = _ALIASES.get(identifier, identifier)
    try:
        return _providers()[canonical]
    except KeyError:
        raise InvalidInputError("Unknown universal provider identity.") from None


def list_providers(operation: str | None = None, access: str | None = None) -> tuple[ProviderSpec, ...]:
    """Filter fixed provider profiles; results are stable and sorted by ID."""
    if operation == "model_generation":
        operation = "model_3d"
    return tuple(
        spec for _, spec in sorted(_providers().items())
        if (operation is None or operation in spec.operations)
        and (access is None or access == spec.access)
    )
