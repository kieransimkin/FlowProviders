# Changelog

## 0.2.0 — universal provider interface (prepared 19 December 2026)

- Add `UniversalProviderClient`, typed inference requests/results, binary input
  files, artifacts, provider profiles, model metadata and resumable job handles.
- Account for all 109 researched access offers in 135 integration profiles:
  54 native APIs, 5 official OAuth MCPs, and explicit external, demo, compute,
  local, unavailable, unverified and retired access profiles.
- Implement language/retrieval/moderation/vision protocols and native image,
  audio, music, video and 3D codecs, including specialist RasterMoves candidates.
  Preserve provider-specific model controls and LoRA parameters.
- Add submit, poll, wait, cancellation acknowledgement, bounded artifact download,
  model discovery and a JSON CLI. Preserve remote job handles on waiting failures
  without automatically resubmitting failed paid requests.
- Add official Streamable HTTP MCP lifecycle/tool discovery/calls, Gradio HTTP
  queue/SSE support, and an optional WSGI bridge around host-owned model runtimes.
- Extend credential schemas and encrypted-vault references. Keep free web
  allowances separate from API balances and conditional trial/grant entitlements.
- Retain bounded text streaming, pricing, compatible-service and Potbot-facing
  contracts. Add mocked wire-contract, lifecycle and boundary regression tests.

## 0.1.0

- Extract remote model discovery, text and native tool-call protocols from Potbot.
- Support OpenAI, Anthropic, Gemini, xAI, EvoLink and registered OpenAI-compatible services.
- Standardize provider configuration, model listing, pricing and streaming contracts.
- Provide optional authenticated encrypted secret storage and host-managed authorization.
- Preserve bounded streaming, redaction, explicit disclosure and no implicit retries.
- Port Potbot's cross-platform repository and scratch-storage safeguards: LF/CRLF policy, Git checkout gate, private pytest runs, inherited Windows ACLs, bounded cleanup and short Unix socket paths.
