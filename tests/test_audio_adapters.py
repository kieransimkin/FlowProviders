"""Audio wire contracts: raw bytes, multipart, base64 and asynchronous jobs."""

import base64
import json

import pytest

from flowproviders.audio_adapters import (
    decode_audio,
    decode_audio_poll,
    prepare_audio,
    prepare_audio_cancel,
    prepare_audio_poll,
)
from flowproviders.errors import CapabilityUnavailableError, InvalidInputError, SchemaViolationError
from flowproviders.universal_types import InferenceRequest, InferenceResult, InputFile, ProviderSpec


def spec(provider, *operations):
    return ProviderSpec(provider, provider, "audio", "https://example.com", operations)


def test_eleven_tts_routes_voice_and_query_without_discarding_native_options():
    request = InferenceRequest("elevenlabs", "text_to_speech", "eleven_multilingual_v2",
                               {"text": "Hello", "voice_id": "voice/id"},
                               {"output_format": "mp3_44100_128", "voice_settings": {"stability": 0.5}})
    prepared = prepare_audio(request, spec("elevenlabs"), {})
    assert prepared.path == "/v1/text-to-speech/voice%2Fid"
    assert prepared.json == {"text": "Hello", "model_id": "eleven_multilingual_v2", "voice_settings": {"stability": 0.5}}
    assert prepared.params == {"output_format": "mp3_44100_128"}
    assert prepared.response_format == "binary"
    assert request.inputs["voice_id"] == "voice/id"
    prepared.json["voice_settings"]["stability"] = 1
    assert request.parameters["voice_settings"]["stability"] == 0.5


def test_eleven_tts_does_not_invent_a_voice_or_accept_conflicting_model():
    with pytest.raises(InvalidInputError):
        prepare_audio(InferenceRequest("elevenlabs", "text_to_speech", inputs={"text": "Hello"}), spec("elevenlabs"), {})
    with pytest.raises(InvalidInputError):
        prepare_audio(InferenceRequest("elevenlabs", "text_to_speech", "model-a", {"text": "Hello", "voice_id": "v", "model_id": "model-b"}), spec("elevenlabs"), {})


def test_eleven_transcription_remains_multipart_with_file_or_url():
    file = InputFile("clip.wav", b"RIFFaudio", "audio/wav")
    request = InferenceRequest("elevenlabs", "speech_to_text", "scribe_v3", {"diarize": True}, files={"audio": file})
    prepared = prepare_audio(request, spec("elevenlabs"), {})
    assert prepared.files == {"file": file}
    assert prepared.json == {"model_id": "scribe_v3", "diarize": True}
    url_request = InferenceRequest("elevenlabs", "speech_to_text", "scribe_v3", {"cloud_storage_url": "https://example.com/a.wav"})
    by_url = prepare_audio(url_request, spec("elevenlabs"), {})
    assert by_url.files["cloud_storage_url"].filename is None
    assert by_url.files["cloud_storage_url"].content == b"https://example.com/a.wav"
    assert "cloud_storage_url" not in by_url.json
    with pytest.raises(InvalidInputError):
        prepare_audio(InferenceRequest("elevenlabs", "speech_to_text", "scribe_v3", {"cloud_storage_url": "https://example.com/a.wav"}, files={"file": file}), spec("elevenlabs"), {})


@pytest.mark.parametrize(("operation", "inputs", "path"), [
    ("audio_generation", {"text": "Waves", "duration_seconds": 5}, "/v1/sound-generation"),
    ("music_generation", {"prompt": "Calm piano", "music_length_ms": 30000}, "/v1/music"),
])
def test_eleven_creative_operations_use_documented_routes(operation, inputs, path):
    prepared = prepare_audio(InferenceRequest("elevenlabs", operation, inputs=inputs), spec("elevenlabs"), {})
    assert prepared.path == path
    assert prepared.json == inputs
    assert prepared.response_format == "binary"


def test_music_prompt_and_composition_plan_are_exclusive():
    with pytest.raises(InvalidInputError):
        prepare_audio(InferenceRequest("elevenlabs", "music_generation", inputs={"prompt": "music", "composition_plan": {"sections": []}}), spec("elevenlabs"), {})


def test_deepgram_stt_uses_raw_bytes_or_url_and_native_query_parameters():
    audio = InputFile("recording.wav", b"audio", "audio/wav")
    raw = prepare_audio(InferenceRequest("deepgram", "speech_to_text", "nova-3", parameters={"diarize": True}, files={"file": audio}), spec("deepgram"), {})
    assert raw.content == b"audio" and raw.files == {} and raw.json is None
    assert raw.headers == {"Content-Type": "audio/wav"}
    assert raw.params == {"model": "nova-3", "diarize": True}
    url = prepare_audio(InferenceRequest("deepgram", "speech_to_text", "nova-3", {"url": "https://example.com/audio.wav"}, {"smart_format": True}), spec("deepgram"), {})
    assert url.json == {"url": "https://example.com/audio.wav"}
    assert url.params == {"model": "nova-3", "smart_format": True}


@pytest.mark.parametrize(("model", "path"), [("aura-2-thalia-en", "/v1/speak"), ("flux-alexis-en", "/v2/speak")])
def test_deepgram_tts_versions_and_binary_decoding(model, path):
    request = InferenceRequest("deepgram", "text_to_speech", model, {"text": "Hello"}, {"encoding": "mp3"})
    prepared = prepare_audio(request, spec("deepgram"), {})
    assert prepared.path == path and prepared.json == {"text": "Hello"}
    assert prepared.params == {"model": model, "encoding": "mp3"}
    result = decode_audio(request, spec("deepgram"), b"ID3audio", "audio/mpeg")
    assert result.output == b"ID3audio"
    assert result.artifacts[0].data == b"ID3audio" and result.artifacts[0].mime_type == "audio/mpeg"


def test_deepgram_callback_is_queued_without_fictional_poll_or_cancel():
    request = InferenceRequest("deepgram", "text_to_speech", "flux-alexis-en", {"text": "Hello"}, {"callback": "https://example.com/callback"})
    assert prepare_audio(request, spec("deepgram"), {}).response_format == "json"
    result = decode_audio(request, spec("deepgram"), {"request_id": "request-one"})
    assert result.status == "queued" and result.metadata["delivery"] == "callback"
    with pytest.raises(CapabilityUnavailableError):
        prepare_audio_poll(result, spec("deepgram"), {})
    assert prepare_audio_cancel(result, spec("deepgram"), {}) is None


def test_assemblyai_upload_and_transcript_lifecycle_preserve_native_result():
    definition = spec("assemblyai")
    upload = prepare_audio(InferenceRequest("assemblyai", "audio_upload", files={"file": InputFile("a.mp3", b"bytes", "audio/mpeg")}), definition, {})
    assert upload.path == "/v2/upload" and upload.content == b"bytes" and not upload.files
    request = InferenceRequest("assemblyai", "speech_to_text", "assemblyai-stt-3-7", {"audio_url": "https://cdn.assemblyai.com/upload/id"}, {"speaker_labels": True})
    prepared = prepare_audio(request, definition, {})
    assert prepared.path == "/v2/transcript"
    assert prepared.json["speech_models"] == ["assemblyai-stt-3-7"]
    assert prepared.json["speaker_labels"] is True
    initial = decode_audio(request, definition, {"id": "job/one", "status": "queued"})
    assert initial.status == "queued" and initial.job_id == "job/one"
    assert prepare_audio_poll(initial, definition, {}).path == "/v2/transcript/job%2Fone"
    processing = decode_audio_poll(initial, definition, {"id": "job/one", "status": "processing"})
    assert processing.status == "running"
    native = {"id": "job/one", "status": "completed", "text": "Hello", "words": [{"text": "Hello", "start": 100, "end": 200}], "future_field": 123}
    result = decode_audio_poll(processing, definition, native)
    assert result.status == "succeeded" and result.output == native
    assert result.model == request.model and result.metadata == initial.metadata
    assert prepare_audio_cancel(initial, definition, {}) is None
    assert decode_audio_poll(initial, definition, {"id": "job/one", "status": "error", "error": "failed"}).status == "failed"
    failed_initial = decode_audio(request, definition, {"id": "job/one", "status": "error", "error": "failed"})
    assert failed_initial.status == "failed" and failed_initial.job_id == "job/one"
    assert decode_audio_poll(initial, definition, {"status": "future-state"}).status == "unknown"
    with pytest.raises(SchemaViolationError):
        decode_audio_poll(initial, definition, {"id": "different-job", "status": "completed"})


def test_assemblyai_local_audio_requires_explicit_upload_step():
    with pytest.raises(InvalidInputError):
        prepare_audio(InferenceRequest("assemblyai", "speech_to_text", files={"file": InputFile("a.wav", b"audio")}), spec("assemblyai"), {})


def test_assemblyai_tts_uses_its_separate_spec_and_native_model_field():
    definition = ProviderSpec("assemblyai-tts", "AssemblyAI TTS", "audio", "https://tts.us.assemblyai.com", ("text_to_speech",))
    request = InferenceRequest("assemblyai-tts", "text_to_speech", "assemblyai-tts-1-1", {"text": "Hello", "voice_id": "aai-montgomery"}, {"container": "wav", "stream": False})
    prepared = prepare_audio(request, definition, {})
    assert prepared.path == "/v1/speech"
    assert prepared.json["model_id"] == "assemblyai-tts-1-1" and prepared.json["stream"] is False
    assert prepared.response_format == "binary"


def test_hume_current_audio_decisions_multipart_json_contract():
    audio = InputFile("clip.wav", b"audio", "audio/wav")
    questions = {"music": {"type": "noul", "instructions": "Is music audible?"}}
    request = InferenceRequest("hume", "audio_decisions", inputs={"questions": questions, "context": "A phone call."}, files={"file": audio})
    prepared = prepare_audio(request, spec("hume"), {})
    assert prepared.path == "/v0/decisions/file"
    assert prepared.files["file"] is audio
    part = prepared.files["request"]
    assert part.filename is None and part.mime_type == "application/json"
    assert json.loads(part.content) == request.payload()
    native = {"run_id": "run-one", "answers": {"music": 0.1}, "received": {"input_tokens": 100}}
    result = decode_audio(request, spec("hume"), native)
    assert result.status == "succeeded" and result.output == native and result.usage == {"input_tokens": 100}
    with pytest.raises(CapabilityUnavailableError):
        prepare_audio_poll(result, spec("hume"), {})


@pytest.mark.parametrize(("operation", "path"), [
    ("audio_expression_measurement", "/v1/expression/audio/file"),
    ("image_expression_measurement", "/v1/expression/video/file"),
])
def test_hume_expression_configuration_is_json_part(operation, path):
    request = InferenceRequest("hume", operation, inputs={"config": {"measurement_timer_ms": 5000}}, files={"file": InputFile("clip.wav", b"bytes", "audio/wav")})
    prepared = prepare_audio(request, spec("hume"), {})
    assert prepared.path == path
    assert json.loads(prepared.files["config"].content) == {"measurement_timer_ms": 5000}
    assert prepared.files["config"].mime_type == "application/json"


def test_hume_retired_voice_endpoint_is_not_guessed():
    with pytest.raises(CapabilityUnavailableError):
        prepare_audio(InferenceRequest("hume", "text_to_speech", inputs={"text": "Hello"}), spec("hume"), {})


def test_mimo_tts_uses_assistant_target_and_decodes_base64_audio():
    request = InferenceRequest("xiaomi-mimo", "text_to_speech", "mimo-v2.5-tts", {"text": "Hello"}, {"audio": {"format": "wav", "voice": "mimo_default"}})
    prepared = prepare_audio(request, spec("xiaomi-mimo"), {})
    assert prepared.path == "/chat/completions"
    assert prepared.json["messages"] == [{"role": "assistant", "content": "Hello"}]
    assert "text" not in prepared.json
    native = {"choices": [{"message": {"audio": {"data": base64.b64encode(b"RIFFaudio").decode()}}}], "usage": {"output_tokens": 20}}
    result = decode_audio(request, spec("xiaomi-mimo"), native)
    assert result.output == native and result.artifacts[0].data == b"RIFFaudio"
    assert result.artifacts[0].mime_type == "audio/wav" and result.usage == {"output_tokens": 20}
    with pytest.raises(SchemaViolationError):
        decode_audio(request, spec("xiaomi-mimo"), {"choices": [{"message": {"audio": {"data": "not base64!"}}}]})


def test_mimo_native_clone_payload_and_asr_file_are_not_generic_audio_routes():
    native = {"messages": [{"role": "user", "content": "Speak softly"}, {"role": "assistant", "content": "Hello"}], "audio": {"format": "mp3", "voice": "base64-reference"}}
    clone = prepare_audio(InferenceRequest("xiaomi-mimo", "text_to_speech", "mimo-v2.5-tts-voiceclone", native), spec("xiaomi-mimo"), {})
    assert clone.json["audio"] == native["audio"] and clone.json["messages"] == native["messages"]
    request = InferenceRequest("xiaomi-mimo", "speech_to_text", "mimo-v2.5-asr", files={"file": InputFile("speech.mp3", b"MP3bytes", "audio/mpeg")})
    prepared = prepare_audio(request, spec("xiaomi-mimo"), {})
    assert prepared.json["messages"][0]["content"][0]["input_audio"] == {"data": base64.b64encode(b"MP3bytes").decode(), "format": "mp3"}
    response = {"choices": [{"message": {"content": "Hello"}}]}
    assert decode_audio(request, spec("xiaomi-mimo"), response).output == response


def test_unsupported_streams_and_unrelated_provider_identity_fail_before_dispatch():
    with pytest.raises(CapabilityUnavailableError):
        prepare_audio(InferenceRequest("xiaomi-mimo", "text_to_speech", "mimo-v2.5-tts", {"text": "Hello"}, {"stream": True}), spec("xiaomi-mimo"), {})
    with pytest.raises(InvalidInputError):
        prepare_audio(InferenceRequest("elevenlabs", "text_to_speech", inputs={"text": "Hello", "voice_id": "v"}), spec("deepgram"), {})
    with pytest.raises(CapabilityUnavailableError):
        prepare_audio(InferenceRequest("udio", "music_generation", inputs={"prompt": "music"}), spec("udio"), {})
    with pytest.raises(InvalidInputError):
        prepare_audio(InferenceRequest("deepgram", "text_to_speech", inputs={"text": "Hello"}, files={"file": InputFile("clip.wav", b"unused")}), spec("deepgram"), {})


def test_binary_or_job_shape_mismatches_fail_explicitly():
    with pytest.raises(SchemaViolationError):
        decode_audio(InferenceRequest("assemblyai", "speech_to_text"), spec("assemblyai"), {"status": "queued"})
    with pytest.raises(SchemaViolationError):
        decode_audio(InferenceRequest("elevenlabs", "text_to_speech"), spec("elevenlabs"), {})
    with pytest.raises(SchemaViolationError):
        decode_audio(InferenceRequest("deepgram", "speech_to_text"), spec("deepgram"), b"not-json")
