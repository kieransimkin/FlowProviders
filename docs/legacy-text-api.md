# Original bounded text API

A Python 3.12+ library for remote model discovery and bounded text inference. It
has no dependency on Potbot, its database, agent framework, local inference
runtime or workspace state. The library is distributed independently and
Potbot consumes its released wheel. Install from PyPI after the first publication,
or build the package from a local checkout:

```sh
python -m pip install 'FlowProviders[encryption]'
# Local development before publication:
python -m pip install -e '.[dev,encryption]'
python -m pytest
python -m build
```

The distribution name is `FlowProviders` and the Python import namespace is
`flowproviders`. No Potbot source is bundled. This API remains supported in 0.2.0.
See [RELEASING.md](../RELEASING.md) for the release procedure.

## Adapter contract

Every bound adapter implements `ModelProvider`:

- `definition`: identity, fixed API destinations, supported protocols and pricing source.
- `configuration_schema()`: typed configuration variables, defaults, choices, secret
  and encrypted-storage flags, environment overrides and opaque secret references.
- `list_models()`: bounded paginated metadata discovery, model IDs, modality and
  capability hints, token limits, and price records when known.
- `get_model_cost(model, catalog=None)`: price for an exact discovered model, or `None`.
  Passing a previously fetched catalogue avoids repeating the network request.
- `stream(request, operation_id, cancelled=None, before_dispatch=None)`: bounded
  request/response streaming and provider-reported usage. The host must supply an
  explicit disclosure authorizer before generation is possible.
- `stop(operation_id)`: stop local transport activity; does not claim remote
  execution or billing was cancelled.

The native adapters support OpenAI (Responses and Chat Completions), Anthropic
(Messages), Gemini (generateContent streaming), xAI (Responses and Chat
Completions), and EvoLink (native routes plus Chat Completions). Additional
OpenAI-compatible services are registered by exact `compatible-*` ID and
operator-approved API root. Catalogue metadata does not qualify a model for
reasoning or coding, and media-only catalogue entries are not text-generation
routes. Native tool-call encoding and terminal stream decoding are reusable;
tool admission and execution stay in the host.

## Configuration and credentials

All built-in providers declare an `api_key` variable with `secret=True` and
`encrypted=True`. The original environment variable names are retained:
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `XAI_API_KEY` and
`EVOLINK_API_KEY`. Compatible services also declare `base_url` (required) and
`output_limit_field` (optional, `max_tokens` or `max_completion_tokens`). Their
existing `POTBOT_COMPATIBLE_*_API_KEY` variable names remain supported.

`ProviderConfiguration.configure` validates public settings before saving a
supplied key through a `SecretStore`. Its public representation contains only
opaque references and public options. Environment overrides are resolved at use
time and are not copied into persistent storage. The application is responsible
for supplying a secure vault implementation. Potbot continues using its native
credential store, including host custody where configured. No credential
migration or new password is required.

For standalone use, `EncryptedSecretStore` offers authenticated Fernet encryption
at rest with atomic writes and an externally managed master key. Retrieve that
key from an OS vault or a suitable password-derived key manager; do not store it
next to ciphertext. On Windows place the store inside an ACL-protected directory.
The library checks owner-only permissions on POSIX. Example using a host-owned
vault (`vault` implements `get`, `set` and `delete`):

```python
from flowproviders import HostedProviderClient, ProviderConfiguration

config = ProviderConfiguration.configure("openai", {}, store=vault)
client = HostedProviderClient(config.resolve_secret)
try:
    adapter = client.adapter("openai")
    fields = adapter.configuration_schema()
    models = adapter.list_models()  # metadata GETs; no generation
    for model in models:
        quote = adapter.get_model_cost(model.model, catalog=models)
        print(model.model, None if quote is None else quote.to_dict())
finally:
    client.close()
```

For a compatible service supply `compatible_service=config.compatible_service`
to `HostedProviderClient`. A caller wishing to generate must also supply an
`authorize` callback that enforces its own policy and reservations. No adapter
may select arbitrary URLs from prompts, retry a paid call implicitly, or follow
redirects. Secret references are resolved after authorization on generation.

## Prices and availability

Rates are integer USD micro-units per million text tokens, with timestamp and
source URL. xAI's documented token-rate fields in its model catalogue are
normalized to that unit; unknown and missing values stay unknown. For providers
without a verified machine-readable tariff field, load an exact-model rate card
with `PriceBook.from_records(...)` and supply it to `client.adapter(provider,
prices=book)`. The input is a list of records, each with `provider`, `model` and
`price`; `price` is the `ModelPrice` constructor fields, including `source` set
to `rate_card`, `observed_at` (timezone-aware ISO-8601), and `source_url`. Rates
should be checked against the provider's pricing page and refreshed by the host.

`ModelPrice.estimate(input_tokens, output_tokens)` returns an integer micro-USD
estimate or `None`, not an invoice. Cache premiums, discounts, tools, media,
taxes and special billing modes can differ. Known long-context thresholds have
separate rates. No wildcard rate cards are used. Provider-catalogue prices take
precedence over manually supplied rate cards. Model availability here means
listed by the authenticated account's catalogue, not guaranteed execution or
capacity. Discovery never grants access to generation or changes Potbot's
operator rate ceilings. Potbot exposes the two separately in its model directory.

Price sources: [OpenAI](https://openai.com/api/pricing/),
[Anthropic](https://platform.claude.com/docs/en/about-claude/pricing),
[Gemini](https://ai.google.dev/gemini-api/docs/pricing),
[xAI model API](https://docs.grok.com/developers/rest-api-reference/inference/models),
[EvoLink](https://evolink.ai/pricing). No current prices are hard-coded.

## Host responsibilities

Potbot retains local Ollama deployment, credentials and controller authorization,
trusted output schemas, tool admission, budget reservation, conservative
accounting, discovery caching and API setup. The independent library does not
import Potbot. Its compatibility exception and canonical serialization modules
preserve the original error classes and request fingerprints across the boundary.


Developer setup: see [cross-platform repository hygiene](repository-hygiene.md).
