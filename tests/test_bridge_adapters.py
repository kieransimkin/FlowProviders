"""Bridge codecs preserve jobs and files without claiming browser API access."""

import base64
import hashlib
import json
from dataclasses import replace

import pytest

from flowproviders.bridge_adapters import (
    decode_bridge, decode_bridge_poll, prepare_bridge, prepare_bridge_cancel,
    prepare_bridge_poll, result_from_dict,
)
from flowproviders.errors import InvalidInputError, SchemaViolationError
from flowproviders.universal_types import Artifact, InferenceRequest, InferenceResult, InputFile, ProviderSpec


def spec(family="gradio"):
    return ProviderSpec("custom-app", "Custom app", family, "https://operator.example/app", ("text_generation", "image_generation"))


def gradio_job(**kwargs):
    request = InferenceRequest("custom-app", "text_generation", inputs={"data": ["Hello"]}, **kwargs)
    return decode_bridge(request, spec(), {"event_id": "event-one"}, options={"api_name": "/predict"})


def test_gradio_positional_arguments_session_and_explicit_endpoint():
    request = InferenceRequest("custom-app", "text_generation", inputs={"data": ["Hello", True, 5]}, parameters={"session_hash": "caller-session"})
    prepared = prepare_bridge(request, spec(), {"api_name": "/predict"})
    assert prepared.method == "POST" and prepared.path == "/gradio_api/call/predict"
    assert prepared.json == {"data": ["Hello", True, 5], "session_hash": "caller-session"}
    assert prepared.headers == {} and not prepared.files
    prepared.json["data"].append("changed")
    assert request.inputs["data"] == ["Hello", True, 5]
    with pytest.raises(InvalidInputError):
        prepare_bridge(request, spec(), {})


@pytest.mark.parametrize("endpoint", ["", "//predict", "../predict", ".", "..", "group/predict", "predict?token=secret", "predict#part", "predict%2fother", "https://evil.test/api"])
def test_gradio_endpoint_cannot_change_route(endpoint):
    request = InferenceRequest("custom-app", "text_generation", inputs={"data": []})
    with pytest.raises(InvalidInputError):
        prepare_bridge(request, spec(), {"api_name": endpoint})


def test_gradio_native_endpoint_alternative_and_conflict_are_explicit():
    request = InferenceRequest("custom-app", "text_generation", inputs={"api_name": "/predict", "data": []})
    prepared = prepare_bridge(request, spec(), {})
    assert prepared.json == {"data": []}
    result = decode_bridge(request, spec(), {"event_id": "id"})
    assert result.metadata["api_name"] == "predict"
    with pytest.raises(InvalidInputError):
        prepare_bridge(request, spec(), {"api_name": "other"})


def test_gradio_ack_persists_endpoint_and_poll_format_without_resubmit():
    initial = gradio_job()
    assert initial.status == "queued" and initial.job_id == "event-one"
    assert initial.metadata["api_name"] == "predict"
    saved = InferenceResult(**{**initial.to_dict(), "artifacts": ()})
    poll = prepare_bridge_poll(saved, spec(), {})
    assert poll.method == "GET" and poll.path == "/gradio_api/call/predict/event-one"
    assert poll.response_format == "text" and poll.headers == {"Accept": "text/event-stream"}
    with pytest.raises(InvalidInputError):
        prepare_bridge_poll(initial, spec(), {"api_name": "different"})
    assert prepare_bridge_cancel(initial, spec(), {}) is None


def test_gradio_heartbeat_generating_and_completion_keep_last_native_data():
    stream = ': comment\r\nevent: heartbeat\r\ndata: null\r\n\r\nevent: generating\r\ndata: ["Hel"]\r\n\r\nevent: complete\r\ndata: ["Hello", {"custom": 1}]\r\n\r\n'
    result = decode_bridge_poll(gradio_job(), spec(), stream.encode())
    assert result.status == "succeeded" and result.output == ["Hello", {"custom": 1}]
    assert result.job_id == "event-one" and result.metadata["api_name"] == "predict"
    assert result.metadata["gradio_event"] == "complete"


def test_gradio_multiline_json_unicode_line_separator_and_bom():
    stream = '\ufeffevent: complete\ndata: [\ndata: "hello\u2028world"\ndata: ]\n\n'
    assert decode_bridge_poll(gradio_job(), spec(), stream).output == ["hello\u2028world"]


@pytest.mark.parametrize(("stream", "expected"), [
    ('event: heartbeat\ndata: null\n\n', "queued"),
    ('event: generating\ndata: ["partial"]\n\n', "running"),
    ('event: future_event\ndata: {"value": 1}\n\n', "unknown"),
    ('event: error\ndata: "GPU quota exceeded"\n\n', "failed"),
    ('event: error\ndata: null\n\n', "failed"),
])
def test_gradio_nonterminal_or_error_events_never_become_success(stream, expected):
    previous = gradio_job()
    result = decode_bridge_poll(previous, spec(), stream)
    assert result.status == expected and result.job_id == previous.job_id
    assert not result.artifacts


def test_gradio_filedata_only_exposes_returned_url_not_server_local_path():
    outputs = [{"meta": {"_type": "gradio.FileData"}, "url": "https://app.test/file=asset", "path": "/tmp/private/file.png", "mime_type": "image/png"},
               {"meta": {"_type": "gradio.FileData"}, "path": "/tmp/not-a-download"},
               "https://example.com/a-link-in-text"]
    result = decode_bridge_poll(gradio_job(), spec(), "event: complete\ndata: " + json.dumps(outputs) + "\n\n")
    assert result.output == outputs
    assert result.artifacts == (Artifact(uri="https://app.test/file=asset", mime_type="image/png", kind="image"),)


@pytest.mark.parametrize("stream", [
    "", "not an event", 'event: complete\ndata: ["truncated"]',
    'event: complete\ndata: ["truncated"]\n',
    'event: complete\ndata: {"unexpected": true}\n\n',
    'event: complete\ndata: [NaN]\n\n', 'event: complete\ndata: [1e999]\n\n',
    'event: complete\ndata: invalid-json\n\n',
    'event: error\ndata: null\n\nevent: complete\ndata: []\n\n',
    b"\xff\xfe",
])
def test_gradio_malformed_or_incomplete_sse_is_not_success(stream):
    with pytest.raises(SchemaViolationError):
        decode_bridge_poll(gradio_job(), spec(), stream)


def test_gradio_response_bound_and_malformed_ack_are_explicit():
    job = gradio_job(max_response_bytes=64)
    with pytest.raises(SchemaViolationError):
        decode_bridge_poll(job, spec(), "event: complete\ndata: " + json.dumps(["x" * 100]) + "\n\n")
    request = InferenceRequest("custom-app", "text_generation", inputs={"data": []})
    with pytest.raises(SchemaViolationError):
        decode_bridge(request, spec(), {}, options={"api_name": "predict"})
    failed = decode_bridge(request, spec(), {"error": "unavailable"}, options={"api_name": "predict"})
    assert failed.status == "failed" and failed.job_id is None


def test_gradio_rejects_files_generic_model_and_nonpositional_data():
    for request in (
        InferenceRequest("custom-app", "image_generation", inputs={"data": []}, files={"file": InputFile("a.png", b"image", "image/png")}),
        InferenceRequest("custom-app", "text_generation", "undocumented-model", inputs={"data": []}),
        InferenceRequest("custom-app", "text_generation", inputs={"data": {"prompt": "Hello"}}),
    ):
        with pytest.raises(InvalidInputError):
            prepare_bridge(request, spec(), {"api_name": "predict"})


def test_generic_bridge_carries_request_and_explicit_file_bytes():
    request = InferenceRequest("custom-app", "image_generation", "selected-model", {"prompt": "Sketch"}, {"seed": 5}, files={"image": InputFile("input.png", b"image-bytes", "image/png")})
    prepared = prepare_bridge(request, spec("bridge"), {})
    assert prepared.method == "POST" and prepared.path == "/inference"
    record = prepared.json["files"]["image"]
    assert record == {"filename": "input.png", "mime_type": "image/png", "size_bytes": 11,
                      "sha256": hashlib.sha256(b"image-bytes").hexdigest(), "base64": base64.b64encode(b"image-bytes").decode()}
    assert prepared.json["provider"] == request.provider and prepared.json["operation"] == request.operation
    assert prepared.json["model"] == request.model and prepared.json["parameters"] == {"seed": 5}
    assert "base64" not in request.to_dict()["files"]["image"]


def test_generic_bridge_roundtrip_artifacts_native_output_and_extensions():
    request = InferenceRequest("custom-app", "image_generation", "model")
    native = InferenceResult("custom-app", "image_generation", "model", output={"other": 1},
                             artifacts=(Artifact(data=b"image", mime_type="image/png", kind="image"),), usage={"credits": 1})
    wire = {**native.to_dict(include_data=True), "future_field": {"ok": True}}
    result = decode_bridge(request, spec("bridge"), wire)
    assert result.status == "succeeded" and result.output == native.output
    assert result.artifacts == native.artifacts and result.usage == native.usage
    assert result.metadata["bridge_extensions"] == {"future_field": {"ok": True}}
    assert result.metadata["bridge_protocol"] == "flowproviders-bridge-v1"


def test_generic_bridge_job_poll_cancel_and_identity_survive_serialization():
    request = InferenceRequest("custom-app", "text_generation")
    initial = decode_bridge(request, spec("bridge"), {"status": "queued", "job_id": "job/one"})
    assert prepare_bridge_poll(initial, spec("bridge"), {}).path == "/jobs/job%2Fone"
    cancel = prepare_bridge_cancel(initial, spec("bridge"), {})
    assert cancel.method == "DELETE" and cancel.path == "/jobs/job%2Fone"
    finished = decode_bridge_poll(initial, spec("bridge"), {"status": "succeeded", "job_id": "job/one", "output": {"text": "done"}})
    assert finished.status == "succeeded" and finished.output == {"text": "done"}
    assert finished.job_id == initial.job_id
    assert prepare_bridge_cancel(finished, spec("bridge"), {}) is None
    with pytest.raises(SchemaViolationError):
        decode_bridge_poll(initial, spec("bridge"), {"status": "succeeded", "job_id": "different"})


@pytest.mark.parametrize("wire", [
    {}, {"status": "future"}, {"status": "queued"}, {"status": "running", "job_id": ".."},
    {"status": "succeeded", "provider": "other"}, {"status": "succeeded", "operation": "other"},
    {"status": "succeeded", "usage": []}, {"status": "succeeded", "metadata": []},
    {"status": "succeeded", "output": float("nan")},
    {"status": "succeeded", "artifacts": [{}]},
    {"status": "succeeded", "artifacts": [{"base64": "!bad!"}]},
    {"status": "succeeded", "artifacts": [{"base64": "YQ==", "size_bytes": 2}]},
    {"status": "succeeded", "artifacts": [{"base64": "YQ==", "sha256": "wrong"}]},
])
def test_generic_bridge_rejects_invalid_result_schema(wire):
    with pytest.raises(SchemaViolationError):
        result_from_dict(wire, InferenceRequest("custom-app", "text_generation"))


def test_bridge_codecs_reject_provider_mismatch_before_dispatch():
    request = InferenceRequest("different-provider", "text_generation", inputs={"data": []})
    with pytest.raises(InvalidInputError):
        prepare_bridge(request, spec(), {"api_name": "predict"})
    with pytest.raises(InvalidInputError):
        decode_bridge(request, spec(), {"event_id": "event"}, options={"api_name": "predict"})
