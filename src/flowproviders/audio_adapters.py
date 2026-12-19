"""Pure request/response codecs for documented speech, music and audio APIs.

Authentication, HTTP dispatch, origin restrictions and transfer limits belong to
the universal transport. These codecs retain native JSON and never synthesize a
provider job endpoint. Buffered HTTP is supported; realtime WebSocket protocols
and MiMo's SSE audio protocol require a separate streaming interface.
"""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any
from urllib.parse import quote

from .errors import CapabilityUnavailableError, InvalidInputError, SchemaViolationError
from .universal_types import (
    Artifact,
    InferenceRequest,
    InferenceResult,
    InputFile,
    PreparedRequest,
    ProviderSpec,
)


_FAMILIES = {
    "elevenlabs": "elevenlabs",
    "deepgram": "deepgram",
    "assemblyai": "assemblyai",
    "assemblyai-tts": "assemblyai",
    "hume": "hume",
    "mimo": "mimo",
    "xiaomi-mimo": "mimo",
}
_ASSEMBLY_STATES = {
    "queued": "queued", "processing": "running", "completed": "succeeded",
    "error": "failed",
}
_AUDIO_MIMES = {
    "wav": "audio/wav", "mp3": "audio/mpeg",
    "pcm": "application/octet-stream", "pcm16": "application/octet-stream",
}


def _family(spec: ProviderSpec) -> str:
    family = _FAMILIES.get(spec.id) if spec.adapter == "audio" else _FAMILIES.get(spec.adapter)
    if family is None:
        raise CapabilityUnavailableError("No documented audio codec exists for this provider.")
    return family


def _identity(provider: str, spec: ProviderSpec) -> None:
    if provider != spec.id:
        raise InvalidInputError("Audio request and provider specification must match.")


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 512 or any(ord(c) < 32 for c in value):
        raise InvalidInputError(f"A bounded {name} is required.")
    return quote(value, safe="")


def _model(body: dict[str, Any], request: InferenceRequest, field: str) -> None:
    if request.model:
        if field in body and body[field] != request.model:
            raise InvalidInputError("Native model and selected model must agree.")
        body[field] = request.model


def _require(body: Mapping[str, Any], field: str) -> None:
    if field not in body or body[field] is None or body[field] == "":
        raise InvalidInputError(f"The provider requires {field}.")


def _query(body: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    return {name: body.pop(name) for name in names if name in body}


def _one_file(request: InferenceRequest, *, name: str = "file") -> InputFile:
    if len(request.files) != 1:
        raise InvalidInputError("This audio operation requires exactly one input file.")
    return request.files.get(name) or next(iter(request.files.values()))


def _json_part(value: Any) -> InputFile:
    return InputFile(None, json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), "application/json")


def prepare_audio(
    request: InferenceRequest, spec: ProviderSpec, options: Mapping[str, Any]
) -> PreparedRequest:
    """Encode native buffered audio operations without making network calls."""
    _identity(request.provider, spec)
    family = _family(spec)
    body = request.payload()
    operation = request.operation
    file_operations = {"speech_to_text", "audio_upload", "audio_decisions",
                       "audio_expression_measurement", "image_expression_measurement"}
    if request.files and operation not in file_operations:
        raise InvalidInputError("This operation does not accept uploaded files.")

    if family == "elevenlabs":
        _model(body, request, "model_id")
        if operation == "text_to_speech":
            voice = body.pop("voice_id", options.get("voice_id"))
            path = "/v1/text-to-speech/" + _identifier(voice, "voice_id")
            _require(body, "text")
            params = _query(body, ("output_format", "enable_logging", "optimize_streaming_latency"))
            return PreparedRequest("POST", path, json=body, params=params, response_format="binary")
        if operation == "speech_to_text":
            _require(body, "model_id")
            if "file" in body:
                raise InvalidInputError("Supply audio bytes through request.files, not a JSON file field.")
            if request.files and body.get("cloud_storage_url"):
                raise InvalidInputError("Supply either an audio file or cloud_storage_url.")
            if request.files:
                files = {"file": _one_file(request)}
            else:
                _require(body, "cloud_storage_url")
                # A filename-less part keeps the request multipart even for URL input.
                files = {"cloud_storage_url": InputFile(None, str(body.pop("cloud_storage_url")).encode(), "text/plain")}
            return PreparedRequest("POST", "/v1/speech-to-text", json=body, files=files)
        if operation in {"audio_generation", "sound_effect_generation"}:
            _require(body, "text")
            params = _query(body, ("output_format",))
            return PreparedRequest("POST", "/v1/sound-generation", json=body, params=params, response_format="binary")
        if operation == "music_generation":
            if bool(body.get("prompt")) == bool(body.get("composition_plan")):
                raise InvalidInputError("Music requires exactly one of prompt or composition_plan.")
            params = _query(body, ("output_format",))
            return PreparedRequest("POST", "/v1/music", json=body, params=params, response_format="binary")

    if family == "deepgram":
        _model(body, request, "model")
        if operation == "speech_to_text":
            if request.files:
                if "url" in body:
                    raise InvalidInputError("Supply either raw audio or a URL.")
                audio = _one_file(request)
                return PreparedRequest("POST", "/v1/listen", params=body, content=audio.content,
                                       headers={"Content-Type": audio.mime_type})
            url = body.pop("url", None)
            if not isinstance(url, str) or not url:
                raise InvalidInputError("Deepgram transcription requires an audio URL or input file.")
            return PreparedRequest("POST", "/v1/listen", json={"url": url}, params=body)
        if operation == "text_to_speech":
            _require(body, "text")
            text = body.pop("text")
            selected = body.get("model", "")
            path = "/v2/speak" if isinstance(selected, str) and selected.startswith("flux-") else "/v1/speak"
            response_format = "json" if body.get("callback") else "binary"
            return PreparedRequest("POST", path, json={"text": text}, params=body, response_format=response_format)

    if family == "assemblyai":
        if operation == "audio_upload":
            if body:
                raise InvalidInputError("AssemblyAI upload takes raw file bytes, not JSON fields.")
            audio = _one_file(request)
            return PreparedRequest("POST", "/v2/upload", content=audio.content,
                                   headers={"Content-Type": "application/octet-stream"})
        if operation == "speech_to_text":
            if request.files:
                raise InvalidInputError("Upload local audio with audio_upload, then pass its upload_url as audio_url.")
            _require(body, "audio_url")
            if request.model:
                existing = body.get("speech_models")
                if existing is not None and (not isinstance(existing, list) or request.model not in existing):
                    raise InvalidInputError("speech_models must include the selected model.")
                body.setdefault("speech_models", [request.model])
            return PreparedRequest("POST", "/v2/transcript", json=body)
        if operation == "text_to_speech":
            _require(body, "text")
            _model(body, request, "model_id")
            # The provider's separate TTS base URL belongs in its ProviderSpec.
            return PreparedRequest("POST", "/v1/speech", json=body, response_format="binary")

    if family == "hume":
        if request.model:
            raise InvalidInputError("Current Hume endpoints do not expose a model-selection field.")
        if operation == "audio_decisions":
            audio = _one_file(request)
            native = body.pop("request") if "request" in body else body
            if not isinstance(native, dict) or not isinstance(native.get("questions"), dict):
                raise InvalidInputError("Hume Audio Decisions requires a questions object.")
            if "request" in request.inputs or "request" in request.parameters:
                if body:
                    raise InvalidInputError("Use either request or its native fields, not both.")
            return PreparedRequest("POST", "/v0/decisions/file",
                                   files={"file": audio, "request": _json_part(native)})
        if operation in {"audio_expression_measurement", "image_expression_measurement"}:
            audio = _one_file(request)
            files = {"file": audio}
            if "config" in body:
                files["config"] = _json_part(body.pop("config"))
            path = "/v1/expression/audio/file" if operation == "audio_expression_measurement" else "/v1/expression/video/file"
            return PreparedRequest("POST", path, json=body or None, files=files)

    if family == "mimo" and operation in {"text_to_speech", "speech_to_text"}:
        _model(body, request, "model")
        _require(body, "model")
        if body.get("stream"):
            raise CapabilityUnavailableError("MiMo SSE audio requires a streaming interface; buffered audio is supported.")
        if operation == "text_to_speech":
            if request.files:
                raise InvalidInputError("MiMo voice-clone references belong in the native audio.voice field.")
            if "messages" not in body:
                _require(body, "text")
                body["messages"] = [{"role": "assistant", "content": body.pop("text")}]
            elif "text" in body:
                raise InvalidInputError("Supply either native messages or text.")
        elif request.files:
            if "messages" in body:
                raise InvalidInputError("Supply either native audio messages or an input file.")
            audio = _one_file(request)
            mime = audio.mime_type.lower()
            suffix = (audio.filename or "").lower().rsplit(".", 1)[-1]
            encoding = "mp3" if mime in {"audio/mpeg", "audio/mp3"} or suffix == "mp3" else "wav" if mime in {"audio/wav", "audio/x-wav"} or suffix == "wav" else None
            if encoding is None:
                raise InvalidInputError("MiMo speech recognition accepts MP3 or WAV audio.")
            body["messages"] = [{"role": "user", "content": [{"type": "input_audio", "input_audio": {
                "data": base64.b64encode(audio.content).decode("ascii"), "format": encoding,
            }}]}]
        _require(body, "messages")
        return PreparedRequest("POST", "/chat/completions", json=body)

    raise CapabilityUnavailableError("The provider has no documented codec for this audio operation.")


def _binary_mime(request: InferenceRequest, content_type: str) -> str:
    mime = content_type.split(";", 1)[0].strip().lower()
    if mime and mime != "application/json":
        return mime
    # Missing transport headers do not justify inventing the output encoding.
    return "application/octet-stream"


def decode_audio(
    request: InferenceRequest, spec: ProviderSpec, response: dict[str, Any] | bytes,
    content_type: str = "application/json",
) -> InferenceResult:
    """Retain native responses and expose completed audio as Artifact bytes."""
    _identity(request.provider, spec)
    family = _family(spec)
    if isinstance(response, bytes):
        if request.operation not in {"text_to_speech", "audio_generation", "sound_effect_generation", "music_generation"}:
            raise SchemaViolationError("This audio operation requires a JSON response.")
        return InferenceResult(request.provider, request.operation, request.model, output=response,
                               artifacts=(Artifact(data=response, mime_type=_binary_mime(request, content_type), kind="audio"),))
    if not isinstance(response, dict):
        raise SchemaViolationError("The audio provider returned an invalid response shape.")

    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    result = InferenceResult(request.provider, request.operation, request.model,
                             output=response, usage=usage)
    if family == "assemblyai" and request.operation == "speech_to_text":
        job_id = response.get("id")
        if not isinstance(job_id, str) or not job_id:
            if response.get("error"):
                return replace(result, status="failed")
            raise SchemaViolationError("AssemblyAI returned no transcript identifier.")
        return replace(result, status=_ASSEMBLY_STATES.get(response.get("status"), "unknown"),
                       job_id=job_id, metadata={"poll_url": "/v2/transcript/" + _identifier(job_id, "transcript id")})

    if response.get("error") or response.get("err_code"):
        return replace(result, status="failed")

    if family == "mimo" and request.operation == "text_to_speech":
        try:
            choice = response["choices"][0]
            audio = choice["message"]["audio"]
            encoded = audio["data"]
            if not isinstance(encoded, str):
                raise ValueError
            data = base64.b64decode(encoded, validate=True)
            if len(data) > request.max_response_bytes:
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError, binascii.Error):
            raise SchemaViolationError("MiMo returned no valid bounded base64 audio.") from None
        native_audio = request.payload().get("audio", {})
        audio_format = native_audio.get("format", "wav") if isinstance(native_audio, dict) else "wav"
        return replace(result, artifacts=(Artifact(data=data, mime_type=_AUDIO_MIMES.get(audio_format, "application/octet-stream"), kind="audio"),),
                       metadata={"audio_format": audio_format})

    # Callback acknowledgements cannot be polled using an invented endpoint.
    if family == "deepgram" and request.payload().get("callback"):
        identifier = response.get("request_id")
        if not isinstance(identifier, str) or not identifier:
            raise SchemaViolationError("Deepgram callback acknowledgement has no request_id.")
        return replace(result, status="queued", job_id=identifier, metadata={"delivery": "callback"})
    if family == "elevenlabs" and request.operation == "speech_to_text" and request.payload().get("webhook"):
        identifier = response.get("request_id") or response.get("transcription_id")
        return replace(result, status="queued", job_id=identifier if isinstance(identifier, str) else None,
                       metadata={"delivery": "webhook"})
    if family == "hume":
        identifier = response.get("run_id")
        received = response.get("received")
        return replace(result, job_id=identifier if isinstance(identifier, str) else None,
                       usage=received if isinstance(received, dict) else {})
    if request.operation in {"text_to_speech", "audio_generation", "sound_effect_generation", "music_generation"}:
        raise SchemaViolationError("This audio operation requires an audio response body.")
    return result


def prepare_audio_poll(
    result: InferenceResult, spec: ProviderSpec, options: Mapping[str, Any]
) -> PreparedRequest:
    """Only AssemblyAI transcript jobs have a verified polling contract here."""
    _identity(result.provider, spec)
    if _family(spec) == "assemblyai" and result.operation == "speech_to_text":
        return PreparedRequest("GET", "/v2/transcript/" + _identifier(result.job_id, "transcript id"))
    raise CapabilityUnavailableError("This audio operation has no documented polling endpoint.")


def decode_audio_poll(
    previous: InferenceResult, spec: ProviderSpec, response: dict[str, Any]
) -> InferenceResult:
    """Update a transcript job without losing its operation or model identity."""
    _identity(previous.provider, spec)
    if _family(spec) != "assemblyai" or previous.operation != "speech_to_text":
        raise CapabilityUnavailableError("This audio operation has no documented polling endpoint.")
    if not isinstance(response, dict):
        raise SchemaViolationError("AssemblyAI returned an invalid transcript response.")
    returned_id = response.get("id")
    if returned_id is not None and returned_id != previous.job_id:
        raise SchemaViolationError("AssemblyAI returned a different transcript identifier.")
    return replace(previous, status=_ASSEMBLY_STATES.get(response.get("status"), "unknown"), output=response)


def prepare_audio_cancel(
    result: InferenceResult, spec: ProviderSpec, options: Mapping[str, Any]
) -> PreparedRequest | None:
    """Transcript deletion is not claimed to cancel an in-flight transcription."""
    _identity(result.provider, spec)
    _family(spec)
    return None
