"""Native codecs for language, retrieval, moderation and multimodal model APIs."""

from __future__ import annotations

import base64
from typing import Any, Mapping
from urllib.parse import quote

from .errors import CapabilityUnavailableError, InvalidInputError
from .universal_types import Artifact, InferenceRequest, InferenceResult, InputFile, PreparedRequest, ProviderSpec

_OPENAI_PATHS = {
    "chat": "/chat/completions", "responses": "/responses", "embeddings": "/embeddings",
    "rerank": "/rerank", "moderation": "/moderations", "ocr": "/ocr",
    "image_generation": "/images/generations", "image_edit": "/images/edits",
    "text_to_speech": "/audio/speech", "speech_to_text": "/audio/transcriptions",
}


def _model(request: InferenceRequest, payload: dict[str, Any], *, required: bool = True) -> None:
    if request.model:
        if "model" in payload and payload["model"] != request.model:
            raise InvalidInputError("Payload model must match the selected model.")
        payload["model"] = request.model
    if required and not payload.get("model"):
        raise InvalidInputError("This operation requires an explicit model.")


def _messages(payload: dict[str, Any]) -> None:
    if "messages" not in payload and "prompt" in payload:
        prompt = payload.pop("prompt")
        messages = []
        if "system" in payload:
            messages.append({"role": "system", "content": payload.pop("system")})
        messages.append({"role": "user", "content": prompt})
        payload["messages"] = messages


def prepare_general(request: InferenceRequest, spec: ProviderSpec, options: Mapping[str, Any]) -> PreparedRequest:
    payload = request.payload()
    operation = request.operation
    family = spec.adapter
    if request.files and not (
        (family in {"openai", "jina", "voyage", "puter", "pollinations"} and operation in {"image_edit", "speech_to_text"})
        or (family in {"anthropic", "gemini", "ollama"} and operation != "embeddings")
        or (family == "reka" and operation == "video_upload")
    ):
        raise InvalidInputError("This endpoint does not accept file uploads; use its documented native input structure.")
    if family in {"openai", "jina", "voyage", "puter"}:
        if operation not in _OPENAI_PATHS:
            raise CapabilityUnavailableError("This adapter does not implement the requested endpoint.")
        _model(request, payload, required=operation not in {"moderation"})
        if operation == "chat":
            _messages(payload)
            if "max_completion_tokens" not in payload:
                payload.setdefault("max_tokens", 2048)
            payload["stream"] = False
        if operation == "responses":
            if "prompt" in payload and "input" not in payload:
                payload["input"] = payload.pop("prompt")
            payload.setdefault("max_output_tokens", 2048)
            payload["stream"] = False
        return PreparedRequest("POST", _OPENAI_PATHS[operation], json=payload,
            files=request.files, response_format="binary" if operation == "text_to_speech" else "json")
    if family == "anthropic":
        if operation != "chat":
            raise CapabilityUnavailableError("Anthropic's native adapter implements Messages.")
        _model(request, payload)
        if "messages" not in payload and "prompt" in payload:
            payload["messages"] = [{"role": "user", "content": payload.pop("prompt")}]
        payload.setdefault("max_tokens", 2048)
        payload["stream"] = False
        if request.files:
            blocks = []
            for file in request.files.values():
                if file.mime_type not in {"image/jpeg", "image/png", "image/gif", "image/webp"}:
                    raise InvalidInputError("Anthropic inline vision files require a supported image MIME type.")
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": file.mime_type,
                    "data": base64.b64encode(file.content).decode("ascii")}})
            messages = payload.setdefault("messages", [])
            if not isinstance(messages, list):
                raise InvalidInputError("Anthropic messages must be an array.")
            messages.append({"role": "user", "content": blocks})
        return PreparedRequest("POST", "/messages", json=payload, headers={"anthropic-version": "2023-06-01"})
    if family == "gemini":
        name = request.model.removeprefix("models/")
        if not name or "/" in name or ".." in name:
            raise InvalidInputError("Gemini requires an exact model identifier.")
        if operation == "embeddings":
            if "input" in payload and "content" not in payload:
                value = payload.pop("input")
                if not isinstance(value, str):
                    raise InvalidInputError("Use Gemini content or batchEmbedContents for structured embedding input.")
                payload["content"] = {"parts": [{"text": value}]}
            return PreparedRequest("POST", "/models/" + quote(name, safe="-_.") + ":embedContent", json=payload)
        if operation not in {"chat", "image_generation", "image_edit", "text_to_speech", "speech_to_text", "video_analysis", "ocr"}:
            raise CapabilityUnavailableError("Use a documented Gemini generation operation.")
        if "contents" not in payload and "prompt" in payload:
            payload["contents"] = [{"role": "user", "parts": [{"text": payload.pop("prompt")}]}]
        if "system" in payload:
            payload["systemInstruction"] = {"parts": [{"text": payload.pop("system")}]}
        if request.files:
            contents = payload.setdefault("contents", [])
            if not isinstance(contents, list):
                raise InvalidInputError("Gemini contents must be an array.")
            contents.append({"role": "user", "parts": [
                {"inlineData": {"mimeType": f.mime_type, "data": base64.b64encode(f.content).decode("ascii")}}
                for f in request.files.values()]})
        generation = dict(payload.pop("generationConfig", {}))
        for key, native in {"max_output_tokens": "maxOutputTokens", "temperature": "temperature", "top_p": "topP", "seed": "seed"}.items():
            if key in payload:
                generation[native] = payload.pop(key)
        generation.setdefault("maxOutputTokens", 2048)
        payload["generationConfig"] = generation
        return PreparedRequest("POST", "/models/" + quote(name, safe="-_.") + ":generateContent", json=payload)
    if family == "cohere":
        paths = {"chat": "/chat", "embeddings": "/embed", "rerank": "/rerank", "classify": "/classify"}
        if operation not in paths:
            raise CapabilityUnavailableError("Unsupported Cohere operation.")
        _model(request, payload)
        if operation == "chat":
            _messages(payload)
            payload.setdefault("max_tokens", 2048)
            payload["stream"] = False
        if operation == "embeddings":
            if "input" in payload and "texts" not in payload:
                value = payload.pop("input")
                payload["texts"] = [value] if isinstance(value, str) else value
            payload.setdefault("embedding_types", ["float"])
        return PreparedRequest("POST", paths[operation], json=payload)
    if family == "cloudflare":
        if not request.model:
            raise InvalidInputError("Workers AI requires a model identifier.")
        # The generic /run endpoint avoids model paths and supports native inputs.
        return PreparedRequest("POST", "/run", json={"model": request.model, "input": payload})
    if family == "ollama":
        _model(request, payload)
        if operation == "chat":
            _messages(payload)
            if request.files:
                if any(not file.mime_type.startswith("image/") for file in request.files.values()):
                    raise InvalidInputError("Ollama native chat files must be images.")
                payload.setdefault("messages", []).append({"role": "user", "content": "",
                    "images": [base64.b64encode(f.content).decode("ascii") for f in request.files.values()]})
            native_options = dict(payload.pop("options", {}))
            native_options.setdefault("num_predict", payload.pop("max_tokens", 2048))
            payload["options"] = native_options
            payload["stream"] = False
            return PreparedRequest("POST", "/api/chat", json=payload)
        if operation == "embeddings":
            return PreparedRequest("POST", "/api/embed", json=payload)
        raise CapabilityUnavailableError("Unsupported Ollama operation.")
    if family == "pollinations":
        _model(request, payload)
        if operation == "chat":
            _messages(payload)
            payload.setdefault("max_tokens", 2048)
            payload["stream"] = False
            return PreparedRequest("POST", "/v1/chat/completions", json=payload)
        paths = {"image_generation": "/v1/images/generations", "image_edit": "/v1/images/edits",
            "text_to_speech": "/v1/audio/speech", "speech_to_text": "/v1/audio/transcriptions"}
        if operation not in paths:
            raise CapabilityUnavailableError("This Pollinations operation has no registered native endpoint.")
        return PreparedRequest("POST", paths[operation], json=payload, files=request.files,
            response_format="binary" if operation == "text_to_speech" else "json")
    if family == "reka":
        if operation == "video_analysis":
            return PreparedRequest("POST", "/v2/chat", json=payload)
        if operation == "video_upload":
            files = dict(request.files)
            if not files:
                url = payload.pop("video_url", None)
                if not isinstance(url, str) or not url:
                    raise InvalidInputError("Reka upload requires a file or video_url.")
                files["video_url"] = InputFile(None, url.encode(), "text/plain")
            return PreparedRequest("POST", "/v2/videos", json=payload, files=files)
        if operation == "video_search":
            return PreparedRequest("POST", "/v2/search", json=payload)
        raise CapabilityUnavailableError("Unsupported Reka Vision operation.")
    raise CapabilityUnavailableError("No native codec is registered for this provider.")


def extract_artifacts(value: Any, *, kind: str = "file") -> tuple[Artifact, ...]:
    """Collect provider output URLs/base64 without fetching untrusted destinations."""
    found: list[Artifact] = []
    seen: set[str] = set()

    def visit(item: Any, depth: int = 0) -> None:
        if depth > 16 or len(found) >= 256:
            return
        if isinstance(item, dict):
            encoded = item.get("b64_json")
            inline = item.get("inlineData", item.get("inline_data"))
            mime = item.get("mime_type", item.get("mimeType"))
            if isinstance(inline, dict):
                encoded = inline.get("data")
                mime = inline.get("mimeType", inline.get("mime_type"))
            if isinstance(encoded, str):
                try:
                    data = base64.b64decode(encoded, validate=True)
                    found.append(Artifact(data=data, mime_type=mime or "image/png", kind=kind))
                except (ValueError, TypeError):
                    pass
            for key, sub in item.items():
                if key in {"url", "uri", "image_url", "audio_url", "video_url", "file_url"} and isinstance(sub, str):
                    if sub.startswith("https://") and sub not in seen:
                        seen.add(sub)
                        found.append(Artifact(uri=sub, mime_type=mime, kind=kind))
                elif key not in {"request", "input", "metadata", "urls", "b64_json", "inlineData", "inline_data"}:
                    visit(sub, depth + 1)
        elif isinstance(item, list):
            for sub in item:
                visit(sub, depth + 1)

    visit(value)
    return tuple(found)


def decode_general(request: InferenceRequest, spec: ProviderSpec, response: Any, content_type: str = "application/json") -> InferenceResult:
    if isinstance(response, bytes):
        kind = "audio" if request.operation in {"text_to_speech", "audio_generation", "music_generation"} else "image" if request.operation.startswith("image") else "file"
        return InferenceResult(request.provider, request.operation, request.model,
            output=response, artifacts=(Artifact(data=response, mime_type=content_type, kind=kind),))
    if not isinstance(response, dict):
        raise InvalidInputError("Expected a provider response object.")
    if spec.adapter == "reka" and request.operation == "video_upload":
        state = {"uploading": "running", "uploaded": "succeeded", "failed": "failed"}.get(response.get("status"), "unknown")
        job_id = response.get("video_id")
        if not isinstance(job_id, str) or not job_id:
            raise InvalidInputError("Reka upload omitted its video identifier.")
        return InferenceResult(request.provider, request.operation, request.model, status=state,
            job_id=job_id, output=response, metadata={"upload_only": True})
    failed = bool(response.get("error")) or response.get("success") is False
    value = response.get("result") if spec.adapter == "cloudflare" and "result" in response else response
    usage = response.get("usage", response.get("usageMetadata", {}))
    if not isinstance(usage, dict):
        usage = {}
    kind = "audio" if request.operation == "text_to_speech" else "image" if request.operation.startswith("image") else "file"
    return InferenceResult(request.provider, request.operation, request.model,
        status="failed" if failed else "succeeded", output=value,
        artifacts=extract_artifacts(value, kind=kind), usage=usage,
        metadata={"provider_request_id": response.get("id")})
