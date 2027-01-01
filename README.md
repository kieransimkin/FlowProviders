# FlowProviders

A Python 3.12+ universal AI provider interface for language, retrieval, images,
speech, music, video, 3D, official MCP tools and operator-managed local inference.
It has no dependency on Potbot, RasterMoves, an agent framework or a model runtime.
The package keeps its original bounded text streaming API and adds native
multimodal requests, durable jobs and artifacts.

This branch prepares **0.2.0**. Build and install the reviewed wheel from this
checkout; the version is available from PyPI only after a separate release:

```sh
python -m pip install -e '.[dev,encryption]'
python -m pytest
python -m build
```

The distribution is `FlowProviders`; the Python import is `flowproviders`.
See [RELEASING.md](RELEASING.md) for the release process and
[repository hygiene](docs/repository-hygiene.md) for cross-platform development.

## Universal interface

`UniversalProviderClient` is the shared boundary for new integrations. It uses
one request/result shape while retaining provider-native JSON controls. Model IDs
are explicit and dynamic: no latest model is silently substituted. LoRA,
ControlNet, masks, seeds, voice IDs and other native controls survive intact;
the selected model must actually support those controls.

```python
from flowproviders import InferenceRequest, UniversalProviderClient

def authorize(request):
    # Invoke the host application's existing disclosure and budget policy.
    # Raise to deny; returning None permits the request.
    policy.authorize_provider_request(request.to_dict())

with UniversalProviderClient(authorize=authorize) as providers:
    # Reads GROQ_API_KEY, or inject your existing encrypted secret resolver.
    result = providers.submit(InferenceRequest(
        provider="groq", operation="chat", model=selected_model,
        inputs={"messages": [{"role": "user", "content": "Explain this code"}]},
        parameters={"max_completion_tokens": 1024},
    ))
    print(result.output)  # Complete native response, with separate usage metadata.
```

| Method | Purpose |
|---|---|
| `providers(operation=...)` / `adapter(id).capabilities` | Discover implemented operation families. |
| `access_routes()` / `access_plan(id)` | Inspect free offers, prerequisites and executable versus external routes. |
| `list_models(id)` | Fetch a bounded live model catalogue where a documented endpoint exists. |
| `submit(request)` | Make exactly one native inference submission. |
| `poll(result)` / `wait(result)` | Resume an existing remote job without resubmitting it. |
| `run(request)` | Submit once and wait for a supported asynchronous job. |
| `cancel(result)` | Request documented remote cancellation; acknowledgement does not guarantee a refund. |
| `list_tools(id)` / `call_tool(id, name, arguments)` | Discover and use official OAuth MCP tools. |
| `download(artifact, path, allowed_hosts=...)` | Save bytes or fetch an explicitly approved CDN without provider credentials. |

Operations include chat, Responses, embeddings, reranking, moderation, OCR, image
generation/editing/upscaling/background removal, speech synthesis/transcription,
audio and music generation, video generation/analysis, 3D and specialist Hume
analysis. Every provider declares its implemented subset. A protocol capability
does not qualify every model at that provider for the operation.

Universal submissions use buffered HTTP and asynchronous jobs. The original
`HostedProviderClient.stream` remains the bounded incremental text API; realtime
audio/video protocols are not advertised by the new interface.

See the complete [provider and access coverage](docs/provider-coverage.md),
[native request guide](docs/universal-providers.md),
[RasterMoves integration example](examples/rastermoves_backend.py), and
[original text API](docs/legacy-text-api.md).

## Specialist media and durable jobs

The native media adapters implement fal, Replicate, Runway, Meshy, Tripo, Leonardo,
Recraft, Krea, Adobe Firefly, PixAI and Tensor.Art TAMS. Audio adapters include
ElevenLabs, Deepgram, AssemblyAI, current Hume services and Xiaomi MiMo. General
model APIs also expose their documented media operations.

```python
from flowproviders import InferenceRequest, InferenceResult, JobWaitTimeout

job = providers.submit(InferenceRequest(
    "fal", "image_generation", selected_fal_endpoint,
    inputs={"prompt": prompt},
    parameters=native_model_parameters,  # Includes supported LoRA controls.
))
saved_job = job.to_dict()  # Persist before waiting.
try:
    finished = providers.wait(job, timeout=600)
except JobWaitTimeout as error:
    saved_job = error.result.to_dict()  # Remote work may still be running.

# After a restart, restore and poll this job; do not submit it again.
restored = InferenceResult.from_dict(saved_job)
updated = providers.poll(restored)
```

`JobWaitTimeout` and `JobWaitCancelled` retain `.result`. Polling errors from
`wait` also retain the latest `.result`. Callback/webhook-only jobs return their
handle immediately from `run`; the host receives the eventual webhook. Polling
honours documented intervals and numeric `Retry-After`, without automatic retries
of failed requests. Results retain provider-reported usage, credits and available
rate-limit headers. Unknown price or account balance stays unknown.

`InputFile` carries bounded bytes and a MIME type. Codecs use multipart, raw upload
or native inline media where documented. Unsupported file shapes fail before
dispatch. Many media engines require an already uploaded URL or file ID; the
library does not invent upload endpoints. Outputs can contain multiple image,
audio, video or 3D artifacts. `to_dict(include_data=True)` persists embedded bytes
as base64, and `InferenceResult.from_dict` restores a saved handle.

## Free access and official MCP

The directory accounts for all **109 researched offers** from **19 December
2026**: recurring free quotas, trials, grants, consumer apps, demos, compute offers
and exclusions. The original sources and constraints remain bundled in
[access_routes.json](src/flowproviders/data/access_routes.json). There are **135
provider profiles**, including **54 API profiles and 5 official MCP profiles**.
These counts are not a claim of 109 executable free APIs.

A vendor's free consumer quota and its developer API balance are separate.
Recraft, Meshy, Tripo Studio and Leonardo have official OAuth MCP connections that
can use eligible product credits. Ideogram's MCP is included with free-credit
eligibility marked unverified. The host obtains and refreshes OAuth access tokens
through supported sign-in, then supplies a vault reference or the declared
`*_MCP_ACCESS_TOKEN` variable. FlowProviders initializes the MCP session, discovers
tool schemas and executes the explicitly selected tool. It does not handle login
or refresh tokens, select paid tools automatically or bypass subscription gates.

Consumer-only sites and official coding clients expose an access plan. They do
not fall back to separately billed developer APIs. A host can register an explicit
`external_handlers={provider_id: handler}` integration for an official client;
the handler returns a typed result and remains subject to authorization. Retired,
unavailable and unverified access offers stay visible with their status.

## Gradio, local models and free compute

Gradio demos require the exact app URL, named endpoint and native positional
`data` array from the app's API page. Browser-specific ZeroGPU authentication and
quota requirements are not bypassed. Local Ollama uses the distinct
`ollama-local` profile and an explicit loopback endpoint; the legacy `ollama`
identity in the text API keeps its original semantics.

Colab, Kaggle, Modal, other compute platforms and browser-local runtimes need an
operator-managed inference bridge. Their free compute allowance is not itself a
model endpoint. The optional `BridgeApplication` WSGI adapter serves the documented
bridge contract around a real host-owned model handler. The host owns model
installation, GPU allocation, job persistence and any runtime-specific licences.

## Authentication, endpoints and downloads

The application supplies `authorize(request)` before inference, job actions and
credential resolution. Existing encrypted vault references and environment names
remain compatible. `configuration_schema(id)` exposes provider keys/tokens and
required public options such as Cloudflare `account_id`, Adobe `client_id` and a
bridge `endpoint_url`. Pass configured public options to
`UniversalProviderClient(options={config.provider: config.options}, ...)` and
`config.resolve_secret` as the resolver. Credentials are never retained in public
configuration or job metadata.

Built-in API roots are fixed. Additional deployments use a new `ProviderSpec`
identity, or a local/Gradio/bridge profile with an explicit `endpoint_url`.
Literal loopback HTTP is allowed for configured local runtimes; other roots
require HTTPS. No redirects, implicit paid-call retries, account rotation or
paid fallback are performed.

Returned control URLs stay within the approved API origin and root. For an
account-specific regional control host such as Adobe Firefly, pass an exact host
in `control_hosts={"firefly": ("your-regional-host.adobe.io",)}` after verifying
your provider configuration. Wildcards are rejected; additional control hosts
require HTTPS on port 443. Artifact CDN hosts use the separate
`download(..., allowed_hosts=(... ,))` setting and receive no provider credential,
cookie or inherited client authorization header.

## Command line

```sh
python -m flowproviders providers --operation image_upscale
python -m flowproviders offers
python -m flowproviders schema cloudflare
python -m flowproviders plan recraft-mcp
python -m flowproviders models openrouter
python -m flowproviders tools recraft-mcp
python -m flowproviders submit request.json > job.json
python -m flowproviders poll job.json > updated-job.json
python -m flowproviders download updated-job.json image.png --allow-host approved.cdn.example
```

The explicit inference/job CLI commands are operator actions. Embedded apps
instead use their own authorization policy. Keep credentials in the vault or
environment; pass only public options using `--options options.json` before the
subcommand. CLI file descriptors use
`files: {"file": {"path": "audio.wav", "mime_type": "audio/wav"}}`, relative to the
request document. `--include-data` includes binary artifact bytes in result JSON.

## Compatibility and validation

The original `HostedProviderClient`, `ProviderSelection`, `ProviderRequest`,
`CompatibleService`, pricing and streaming contracts are retained. Non-streaming
compatible requests honor the declared bounded timeout while waiting for their
complete JSON response; native streaming keeps its 30-second idle read cap.
A timeout never retries a possibly dispatched inference.

Existing native provider IDs (including exact Cloudflare Workers AI `@cf/author/model` names),
vault references, environment names and text/media boundary
checks keep their semantics. New consumers use `UniversalProviderClient`; existing
Potbot integrations can migrate incrementally without replacing their vault.

Tests cover native wire contracts, authorization and credential isolation,
multipart/binary input and output, asynchronous jobs, MCP lifecycle, Gradio SSE,
provider catalogue integrity, local bridges and the existing text API. They use
mocked HTTP and in-memory WSGI; they do not prove live account entitlement or
provider availability. Live paid model calls are not part of the test suite.

### Operation progress

Interactive CLI and explicit --progress expose remote operation phase and existing provider polling callback status without logging request content. Default noninteractive stderr contract is retained; JSON stdout unchanged. Mocked CLI regression added.
