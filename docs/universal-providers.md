# Native provider guide

The universal interface uses documented provider protocols for text, embeddings, reranking, images, speech, video, 3D and MCP tools. It also records consumer products, public demos and compute offers whose access requires a separate application or an operator-configured endpoint.

The [coverage reference](provider-coverage.md) lists all **135 provider profiles** and **109 researched offers**, checked on **19 December 2026**. **59 profiles use API or MCP protocols**: 54 API and 5 MCP. These counts describe integration coverage. Current model eligibility, account credit and the price of a request must still be checked against the selected offer and account. The [complete offer JSON](../src/flowproviders/data/access_routes.json) preserves the evidence and constraints.

`UniversalProviderClient` is separate from the existing `HostedProviderClient` text API. Existing text-provider identities and contracts remain available. In the universal interface, `ollama-local` identifies an explicitly configured local runtime; it does not replace the legacy `ollama` identity.

## Choose an executable route

Inspect the access plan before offering a provider in an application:

```python
from flowproviders import UniversalProviderClient, access_routes, list_providers

def make_client(application_authorize, secret_resolver=None):
    return UniversalProviderClient(
        authorize=application_authorize,
        secret_resolver=secret_resolver,
    )

# Supply your application's existing disclosure and budget policy.
client = make_client(application_authorize)

plan = client.access_plan("groq")
print(plan.executable, plan.operations)

image_backends = list_providers(operation="image_generation", access="api")
research_offers = access_routes()
```

`access_plan().executable` means the profile has an implemented/configured route, or a host-registered external handler. It does not resolve credentials, check live quota or prove that a model is free. A profile's operations describe its implemented protocol; each model has its own supported modalities and parameters.

Consumer profiles such as `chatgpt` and `claude-chat` refer to their official applications. Separately configured `openai` and `anthropic` APIs have their own billing. The library does not scrape browser sessions or exchange consumer subscriptions for API credit. Public demos, managed compute, unavailable offers and retired services retain their explicit classifications in the catalogue.

If a provider has a registered model-list endpoint, use `client.list_models(provider_id)`. Returned `ProviderModel` records retain the provider's metadata and set `capabilities_verified=False`. A listing is not evidence of free use, quality or support for every operation. Providers without a registered listing raise `CapabilityUnavailableError`; use their official model documentation.

## Credentials, authorization and request structure

The environment-variable names for all profiles appear in the [coverage table](provider-coverage.md#all-135-provider-profiles). Without a resolver, the client reads the selected profile's environment variable. With a resolver, it asks for a reference such as `secret://providers/groq`. The resolver is authoritative; there is no implicit fallback to a different provider or account.

The host's `application_authorize(request)` callback runs before each inference, polling and cancellation action, and before credential resolution. Returning `False` denies a request; returning `None` or another value permits it. The callback may raise to deny an action. It must not mutate the request. Model discovery and MCP tool listing are read operations and do not invoke this inference hook.

Use the callback to apply your application's existing destination, disclosure and budget rules to the full request. Poll/cancel requests contain `job_action`, `job_id` and `job_metadata` in their inputs. The catalogue's description of a free offer is not a spending authorization.

```python
from flowproviders import InferenceRequest, InputFile

request = InferenceRequest(
    provider="groq",
    operation="chat",
    model=selected_model_id,
    inputs={"messages": [{"role": "user", "content": "Explain this algorithm."}]},
    parameters={"max_tokens": 512},
    timeout_seconds=60,
    max_response_bytes=2 * 1024 * 1024,
)
```

`inputs` and `parameters` contain JSON native to the selected operation. They are merged without silently overwriting duplicate keys. `files` maps field names to immutable `InputFile` values containing bytes, a filename and a media type. Credentials stay in the configured resolver/environment, not these inputs.

The examples below assume an initialized `client` with your application's authorization policy. Variables such as `selected_model_id`, `voice_id` and `approved_lora_url` are values selected from the provider's current account and schema. No example claims that a named model is the latest or universally free.

## Groq chat and native generation controls

The Groq profile uses its documented OpenAI-compatible root. Native message content, tool definitions and generation controls remain in the JSON payload. The buffered interface sets streaming off.

```python
request = InferenceRequest(
    "groq",
    "chat",
    selected_model_id,
    inputs={
        "messages": [
            {"role": "system", "content": "Explain in plain language."},
            {"role": "user", "content": "How does binary search work?"},
        ]
    },
    parameters={"max_completion_tokens": 512},
    timeout_seconds=60,
)
result = client.run(request)
native_response = result.output
```

Use the selected model's supported controls. An explicit `max_completion_tokens` is retained without an additional default `max_tokens`. `result.output` preserves the native response; the library does not reduce every result to a text string. See [Groq's compatibility reference](https://console.groq.com/docs/openai).

Native Anthropic and Gemini routes use their own request formats and authentication. Gemini accepts native `contents`, `generationConfig` and inline media. Anthropic accepts native message blocks. The library can encode supported inline image files for Anthropic, Gemini and local Ollama; unsupported uploads are rejected before dispatch. See [Anthropic Messages](https://platform.claude.com/docs/en/api/messages), [Gemini API](https://ai.google.dev/api) and [Ollama API](https://docs.ollama.com/api).

## Embeddings and reranking

Embeddings and reranking are distinct operations. Choose models appropriate for each one and retain their native task controls.

```python
documents = [
    "Binary search repeatedly halves a sorted search interval.",
    "A hash table uses a hash function to locate a bucket.",
]

embeddings = client.run(InferenceRequest(
    "voyage",
    "embeddings",
    selected_embedding_model_id,
    inputs={"input": documents},
    parameters={"input_type": "document"},
))

ranking = client.run(InferenceRequest(
    "voyage",
    "rerank",
    selected_reranker_model_id,
    inputs={"query": "Search a sorted list", "documents": documents},
    parameters={"top_k": 1, "return_documents": True},
))
```

The selected model controls dimensionality, input size and supported options. The client preserves provider embeddings, ranking scores and usage in the result instead of treating them as chat output. Sources: [Voyage embeddings](https://docs.voyageai.com/reference/embeddings-api) and [Voyage reranking](https://docs.voyageai.com/reference/reranker-api). Jina also has explicit `embeddings` and `rerank` profiles; see [Jina's API documentation](https://jina.ai/embeddings/).

## Model-specific media and LoRA inputs

Media adapters preserve the selected model's schema. A LoRA, reference image, seed or guidance setting is a native model input; there is no universal field that can safely be sent to every model.

### fal queue

This example uses the documented `fal-ai/flux-lora` input schema. It is a concrete schema example, not a claim of free inference or a recommendation that it is the newest image model. Choose a compatible LoRA and review the endpoint's current price before authorizing the request.

```python
fal_job = client.submit(InferenceRequest(
    "fal",
    "image_generation",
    "fal-ai/flux-lora",
    inputs={
        "prompt": "An illustrated tree beside a quiet lake.",
        "loras": [{"path": approved_lora_url, "scale": 0.8}],
        "image_size": "square",
        "num_images": 1,
        "seed": 42,
    },
))
```

fal's queue acknowledgement is a job handle. A completed status can still require a separate result fetch; the adapter retains that state and retrieves the result before claiming success. See the [fal queue contract](https://docs.fal.ai/model-apis/model-endpoints/queue) and [FLUX LoRA input schema](https://fal.ai/models/fal-ai/flux-lora/api).

### Replicate predictions

Replicate's `black-forest-labs/flux-dev-lora` schema uses `lora_weights` and `lora_scale`. Its prediction API receives a native `input` envelope:

```python
replicate_job = client.submit(InferenceRequest(
    "replicate",
    "image_generation",
    "black-forest-labs/flux-dev-lora",
    inputs={
        "input": {
            "prompt": "An illustrated tree beside a quiet lake.",
            "lora_weights": approved_lora_reference,
            "lora_scale": 0.8,
            "num_outputs": 1,
            "seed": 42,
        }
    },
))
```

For versioned community models, pass `owner/name:version` as the selected model, or the documented prediction version in a native envelope. A plain `owner/name` uses the model-specific predictions endpoint. Polling resumes the existing prediction; it does not resubmit model input. See [Replicate's HTTP reference](https://replicate.com/docs/reference/http) and the [model's LoRA schema](https://replicate.com/black-forest-labs/flux-dev-lora/api/schema).

The model registry also includes native media codecs for Runway, Meshy, Tripo, Leonardo, Krea, Firefly, PixAI and Tensor.Art. Their JSON structures differ: for example, Tensor.Art requires native stages and a caller-supplied request ID. Find each official contract in the [coverage table](provider-coverage.md). A free web allowance must be checked separately from its REST API balance.

## Recraft multipart image input

Recraft's background-removal endpoint accepts the image in a multipart `file` field. The codec selects that documented endpoint and the transport builds the multipart body.

```python
from pathlib import Path

image_path = Path("input.png")
cutout = client.run(InferenceRequest(
    "recraft",
    "background_removal",
    inputs={"response_format": "b64_json", "image_format": "png"},
    files={
        "file": InputFile(
            image_path.name,
            image_path.read_bytes(),
            "image/png",
        )
    },
))
```

This REST profile uses the configured `RECRAFT_API_KEY` value as a bearer API token and requires its own API-unit entitlement. The separate `recraft-mcp` profile uses the official MCP account flow. The REST codec accepts URL or base64 results; multipart *output* is not implemented. Nested request controls use native JSON with image URLs/data URLs rather than flat multipart fields. Sources: [Recraft API](https://www.recraft.ai/docs), [endpoint reference](https://www.recraft.ai/docs/api-reference/endpoints) and [background-removal contract](https://www.recraft.ai/docs/api-reference/tools/remove-background).

## ElevenLabs transcription and speech

Transcription uses multipart audio and a native `model_id`. Speech synthesis uses a voice-specific endpoint and can return binary audio.

```python
audio_path = Path("recording.wav")
transcript = client.run(InferenceRequest(
    "elevenlabs",
    "speech_to_text",
    selected_transcription_model_id,
    parameters={"diarize": True},
    files={
        "file": InputFile(
            audio_path.name,
            audio_path.read_bytes(),
            "audio/wav",
        )
    },
))

speech = client.run(InferenceRequest(
    "elevenlabs",
    "text_to_speech",
    selected_speech_model_id,
    inputs={"text": "Your document is ready.", "voice_id": voice_id},
    parameters={"output_format": "mp3_44100_128"},
))
```

The adapter maps the selected model to `model_id` and exposes binary speech in `speech.artifacts`. Voice/model eligibility and audio format remain account-specific. An ElevenLabs webhook or a supported Deepgram callback produces a delivery handle; `run()` returns it instead of inventing a polling endpoint. Sources: [ElevenLabs API overview](https://elevenlabs.io/docs/api-reference/introduction), [transcription](https://elevenlabs.io/docs/api-reference/speech-to-text/convert) and [speech synthesis](https://elevenlabs.io/docs/api-reference/text-to-speech/convert).

For AssemblyAI local audio, explicitly call `audio_upload`, then submit `speech_to_text` with the returned `upload_url` as `audio_url`. Deepgram can send an input file as a raw audio request. These operations have separate native codecs and are not passed through an OpenAI chat endpoint.

## Bound job waiting and keep resumable handles

`submit()` makes one model submission. `poll()` checks an existing handle once. `wait()` polls with time and count limits. `run()` combines submission and bounded waiting, returning immediately for completed or callback-delivered results. The library does not retry a model submission or switch to another account/provider.

Persist a handle as soon as a submission is acknowledged, before waiting:

```python
import json
from flowproviders import InferenceResult, JobWaitCancelled, JobWaitTimeout, ProviderAPIError

def save_handle(path, handle):
    path.write_text(
        json.dumps(handle.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

handle_path = Path("prediction.json")
save_handle(handle_path, replicate_job)

try:
    completed = client.wait(
        replicate_job,
        timeout=120,
        poll_interval=2,
        max_polls=40,
        max_response_bytes=8 * 1024 * 1024,
    )
except (JobWaitTimeout, JobWaitCancelled, ProviderAPIError) as error:
    latest = getattr(error, "result", replicate_job)
    save_handle(handle_path, latest)
    raise
else:
    save_handle(handle_path, completed)

# In a later process, using the same provider identity/configuration:
saved = InferenceResult.from_dict(
    json.loads(handle_path.read_text(encoding="utf-8"))
)
resumed = client.poll(saved)
```

`JobWaitTimeout.result` and `JobWaitCancelled.result` retain the latest remote handle. Provider/domain failures during `wait()` also attach the latest handle as `error.result`. Local timeout or cancellation does not imply remote cancellation, a refund or stopped billing. Use `client.cancel(handle)` only for a provider with a documented cancellation route; an accepted cancellation request still is not proof of a terminal state.

The wait policy observes provider minimum intervals for Runway and Meshy, plus numeric `Retry-After` hints. HTTP redirects, credential forwarding to an unapproved origin and unbounded responses are rejected. These are implementation guarantees of the [universal client](../src/flowproviders/universal.py) and [transport](../src/flowproviders/universal_transport.py); provider-side execution remains governed by its service.

## Artifacts and explicit downloads

`InferenceResult` contains normalized `status`, optional `job_id`, native `output`, `usage`, `metadata` and typed `artifacts`. Each artifact can hold bytes, a URI, MIME type and a kind. Returned URLs are descriptors; they are not downloaded automatically.

```python
destination = Path("result.png")
client.download(
    cutout.artifacts[0],
    destination,
    max_bytes=20 * 1024 * 1024,
    timeout=60,
)
```

For an artifact backed by a remote URL, separately approve its exact CDN host:

```python
client.download(
    completed.artifacts[0],
    Path("generated-image.webp"),
    allowed_hosts=approved_artifact_hosts,
    max_bytes=20 * 1024 * 1024,
    timeout=60,
)
```

`approved_artifact_hosts` is an operator-maintained tuple of reviewed hosts, not a list automatically copied from provider output. Artifact requests carry no provider API key. Destination parents must exist; existing files are protected unless `overwrite=True` is explicitly requested. Byte artifacts require no network request.

## Official MCP tools

The catalogue has official MCP endpoints for Recraft, Meshy, Tripo, Leonardo and Ideogram. Configure the corresponding `*_MCP_ACCESS_TOKEN` environment variable or secret resolver with an access token obtained through the provider's documented OAuth flow. REST API keys and browser cookies are not substituted for OAuth access tokens.

Discover the native tool schemas, select the intended tool in the host application, and pass its exact JSON arguments:

```python
tool_definitions = client.list_tools("recraft-mcp")

# The host selects a documented tool and validates its inputSchema.
tool_result = client.call_tool(
    "recraft-mcp",
    selected_tool_name,
    selected_tool_arguments,
    timeout_seconds=120,
    max_response_bytes=8 * 1024 * 1024,
)
```

The MCP helper performs protocol initialization, the initialized notification and one tool call. It accepts JSON or bounded SSE responses, preserves native structured content and extracts supported media artifacts. It does not run an OAuth login flow, execute server-initiated interactive requests or retry an ambiguous tool call.

The research supports shared free-app credit for four of these official MCP routes; Ideogram's weekly free-credit applicability remains unverified. Source pages: [Recraft MCP](https://www.recraft.ai/mcp), [Meshy remote MCP](https://docs.meshy.ai/en/api/remote-mcp), [Tripo MCP credit rules](https://www.tripo3d.ai/help/mcp/how-do-credits-work-with-tripo-studio-mcp), [Leonardo MCP](https://leonardo.ai/leonardo-mcp) and [Ideogram assistants](https://docs.ideogram.ai/create/ai-assistants). The complete eligibility wording is retained in the offer catalogue.

## Explicit Gradio demo endpoints

A Hugging Face Space directory entry is not itself a Gradio inference URL. Inspect the particular application's API page, confirm that it exposes the supported call protocol, and use its app root, endpoint name and positional input schema.

```python
space_client = UniversalProviderClient(
    authorize=application_authorize,
    options={
        "huggingface-spaces": {
            "endpoint_url": verified_space_app_url,
            "api_name": verified_api_name,
        }
    },
)

space_job = space_client.submit(InferenceRequest(
    "huggingface-spaces",
    "image_generation",
    inputs={"data": positional_inputs_for_that_endpoint},
))
space_result = space_client.wait(
    space_job,
    timeout=90,
    poll_interval=2,
    max_polls=30,
)
```

The implemented flow is `POST /gradio_api/call/{api_name}` followed by bounded SSE retrieval for the returned event. The generic `model` field remains empty; model selection belongs in that app's native positional data. Input files require the app's documented file-reference/upload workflow; this adapter does not invent an upload endpoint or log into a browser session.

An optional `HF_TOKEN` can authenticate a supported Space. Whether anonymous calls are accepted and which queue/ZeroGPU quota applies depends on the selected application and account. Sources: [Hugging Face Spaces](https://huggingface.co/spaces) and [Gradio's HTTP call guide](https://gradio.app/guides/querying-gradio-apps-with-curl).

## Operator-owned compute bridges

Managed compute credit can support a model deployment after the operator sets it up. The `bridge` adapter implements **FlowProviders' own wire contract** for an explicitly configured service; it is not a guessed Modal, Colab, Kaggle, Oracle or cloud-vendor API.

A custom deployment can advertise only the operations its server implements:

```python
from flowproviders import ProviderSpec

worker = ProviderSpec(
    id="studio-worker",
    label="Our image worker",
    adapter="bridge",
    base_url=None,
    operations=("image_generation",),
    credential_env="STUDIO_WORKER_TOKEN",
    access="compute",
    required_options=("endpoint_url",),
)

worker_client = UniversalProviderClient(
    authorize=application_authorize,
    providers=(worker,),
    options={"studio-worker": {"endpoint_url": operator_deployment_url}},
)

worker_job = worker_client.submit(InferenceRequest(
    "studio-worker",
    "image_generation",
    deployed_model_id,
    inputs={"prompt": "A tree beside a lake.", "seed": 42},
))
```

The server must implement these routes relative to the configured endpoint:

| Method and path | Required behaviour |
| --- | --- |
| `POST /inference` | Accept `InferenceRequest.to_dict()` with an additional `base64` field in each file descriptor. |
| `GET /jobs/{job_id}` | Return the same normalized result schema for the existing job. |
| `DELETE /jobs/{job_id}` | Request cancellation when the deployment supports it. |

Responses use the `InferenceResult.to_dict(include_data=True)` shape. An explicit normalized `status` is required. Queued/running results require `job_id`. For example:

```json
{
  "provider": "studio-worker",
  "operation": "image_generation",
  "model": "deployed-model-id",
  "status": "queued",
  "job_id": "job-123",
  "output": null,
  "artifacts": [],
  "usage": {},
  "metadata": {}
}
```

A completed result can return an approved artifact URL or embedded base64 bytes with a matching size/checksum. The client binds the result to the submitted provider and operation and preserves job identity across polls. See the [bridge contract implementation](../src/flowproviders/bridge_adapters.py). Deployment, model licensing, hardware, uptime and provider billing remain the operator's responsibility.

For a local Ollama process, use `ollama-local` with an explicit `endpoint_url` such as a configured literal-loopback HTTP endpoint. It uses Ollama's native API instead of the generic bridge contract. Built-in remote provider roots cannot be overridden through options; use a distinct custom provider identity for another destination.

## Supported scope and remaining boundaries

The implemented interface is synchronous and buffered. It supports bounded job polling, native JSON, supported multipart/raw uploads, binary results, Gradio SSE completion and MCP Streamable HTTP. It does not provide generic token streaming, realtime voice WebSockets, automatic account creation, browser automation, model deployment, grant approval or a way around provider limits.

Direct model choice and native schemas are intentional. A provider catalogue entry cannot prove a particular model's capabilities, live availability or zero price. Unavailable operations fail before dispatch instead of being silently sent to an unrelated endpoint.

The [generated coverage reference](provider-coverage.md), [full offer JSON](../src/flowproviders/data/access_routes.json), [catalogue tests](../tests/test_catalog.py) and [mock HTTP integration tests](../tests/test_universal_integration.py) provide the evidence trail for routing and the implemented request contracts.
