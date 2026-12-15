# Changelog

## 0.1.0

- Extract remote model discovery, text and native tool-call protocols from Potbot.
- Support OpenAI, Anthropic, Gemini, xAI, EvoLink and registered OpenAI-compatible services.
- Standardize provider configuration, model listing, pricing and streaming contracts.
- Provide optional authenticated encrypted secret storage and host-managed authorization.
- Preserve bounded streaming, redaction, explicit disclosure and no implicit retries.
- Port Potbot's cross-platform repository and scratch-storage safeguards: LF/CRLF policy, Git checkout gate, private pytest runs, inherited Windows ACLs, bounded cleanup and short Unix socket paths.
