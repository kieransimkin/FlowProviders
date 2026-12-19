"""Wire-contract fixtures for specialist media APIs; no paid calls or keys."""

from dataclasses import replace

import pytest

from flowproviders.errors import CapabilityUnavailableError, InvalidInputError, SchemaViolationError
from flowproviders.media_adapters import (
    MEDIA_OPERATIONS,
    decode_media,
    decode_media_poll,
    prepare_media,
    prepare_media_cancel,
    prepare_media_poll,
)
from flowproviders.universal_types import InferenceRequest, InferenceResult, InputFile, ProviderSpec


def spec(provider):
    return ProviderSpec(provider, provider, "media", "https://api.example.test", MEDIA_OPERATIONS[provider])


@pytest.mark.parametrize("provider,operation,model,inputs,options,path", [
    ("fal", "image_generation", "fal-ai/example/edit", {"prompt": "test"}, {}, "/fal-ai/example/edit"),
    ("replicate", "video_generation", "owner/video", {"prompt": "test"}, {}, "/models/owner/video/predictions"),
    ("runway", "video_generation", "selected-video", {"promptImage": "https://assets.test/in.png", "ratio": "1280:720"}, {}, "/image_to_video"),
    ("runway", "video_generation", "selected-video", {"promptText": "test"}, {}, "/text_to_video"),
    ("runway", "image_upscale", "selected-upscaler", {"imageUri": "https://assets.test/in.png"}, {}, "/image_upscale"),
    ("meshy", "model_3d", "chosen-geometry", {"prompt": "test", "should_texture": False}, {}, "/text-to-3d"),
    ("meshy", "model_3d", "chosen-geometry", {"image_url": "https://assets.test/in.png", "texture_model": "chosen-texture"}, {}, "/image-to-3d"),
    ("tripo", "model_3d", "chosen-geometry", {"input": "file_example"}, {}, "/generation/image-to-model"),
    ("tripo", "model_3d", "chosen-geometry", {"prompt": "test"}, {}, "/generation/text-to-model"),
    ("leonardo", "image_generation", "flux-dev", {"prompt": "test", "quantity": 1}, {}, "/v2/generations"),
    ("recraft", "image_generation", "selected-vector-model", {"prompt": "test"}, {}, "/images/generations"),
    ("recraft", "background_removal", "", {"image_url": "https://assets.test/in.png"}, {}, "/images/removeBackground"),
    ("krea", "image_generation", "image/krea/krea-3", {"prompt": "test"}, {}, "/generate/image/krea/krea-3"),
    ("firefly", "image_generation", "image4_standard", {"prompt": "test"}, {"client_id": "public-client-id"}, "/v3/images/generate-async"),
    ("pixai", "image_generation", "selected-version-id", {"prompt": "test"}, {}, "/image/create"),
    ("tensorart", "image_generation", "selected-model", {"requestId": "unique-1", "stages": [{"type": "DIFFUSION", "diffusion": {"prompts": [{"text": "test"}]}}]}, {}, "/v1/jobs"),
])
def test_native_submit_contracts(provider, operation, model, inputs, options, path):
    request = InferenceRequest(provider, operation, model, inputs)
    before = request.to_dict()
    prepared = prepare_media(request, spec(provider), options)
    assert prepared.method == "POST"
    assert prepared.path == path
    assert "Authorization" not in prepared.headers
    assert request.to_dict() == before
    if provider == "runway":
        assert prepared.headers["X-Runway-Version"] == "2024-11-06"
    if provider == "firefly":
        assert prepared.headers == {"x-api-key": "public-client-id", "x-model-version": "image4_standard"}
    if provider == "pixai":
        assert prepared.json["modelVersionId"] == model
    if provider == "meshy":
        assert prepared.json["ai_model"] == model


def test_replicate_version_and_native_webhook_envelope():
    request = InferenceRequest("replicate", "image_generation", "owner/model:version123",
        {"prompt": "test"}, {"webhook": "https://callback.test/result", "webhook_events_filter": ["completed"]})
    prepared = prepare_media(request, spec("replicate"), {"wait_seconds": 20})
    assert prepared.path == "/predictions"
    assert prepared.json == {
        "version": "owner/model:version123", "input": {"prompt": "test"},
        "webhook": "https://callback.test/result", "webhook_events_filter": ["completed"],
    }
    assert prepared.headers["Prefer"] == "wait=20"
    with pytest.raises(InvalidInputError):
        prepare_media(request, spec("replicate"), {"wait_seconds": 61})


def test_leonardo_preserves_native_parameters_without_double_wrapping():
    request = InferenceRequest("leonardo", "image_generation", "flux-dev",
        {"parameters": {"prompt": "test", "guidances": {"content": []}}, "public": False})
    prepared = prepare_media(request, spec("leonardo"), {})
    assert prepared.json == {**request.payload(), "model": "flux-dev"}
    bare = InferenceRequest("leonardo", "image_generation", "flux-dev", {"prompt": "test", "public": False})
    assert prepare_media(bare, spec("leonardo"), {}).json == {
        "model": "flux-dev", "public": False, "parameters": {"prompt": "test"},
    }


def test_fal_queue_then_result_and_completion_error():
    request = InferenceRequest("fal", "image_generation", "fal-ai/example/edit", {"prompt": "test"})
    initial = {
        "request_id": "task-1", "status": "IN_QUEUE",
        "status_url": "https://queue.fal.run/fal-ai/example/requests/task-1/status",
        "response_url": "https://queue.fal.run/fal-ai/example/requests/task-1",
        "cancel_url": "https://queue.fal.run/fal-ai/example/requests/task-1/cancel",
    }
    result = decode_media(request, spec("fal"), initial)
    assert result.status == "queued" and result.output == initial
    assert prepare_media_poll(result, spec("fal"), {}).path == initial["status_url"]
    assert prepare_media_cancel(result, spec("fal"), {}).method == "PUT"
    completed = decode_media_poll(result, spec("fal"), {"status": "COMPLETED"})
    assert completed.status == "running" and not completed.done
    assert prepare_media_poll(completed, spec("fal"), {}).path == initial["response_url"]
    output = {"images": [{"url": "https://assets.test/output.png", "content_type": "image/png"}]}
    finished = decode_media_poll(completed, spec("fal"), output)
    assert finished.status == "succeeded" and finished.output == output
    assert finished.artifacts[0].uri == "https://assets.test/output.png"
    assert finished.artifacts[0].mime_type == "image/png"
    failed = decode_media_poll(result, spec("fal"), {"status": "COMPLETED", "error": "model failed", "error_type": "model_error"})
    assert failed.status == "failed" and not failed.artifacts


@pytest.mark.parametrize("provider,response,poll", [
    ("replicate", {"id": "task-1", "status": "starting"}, "/predictions/task-1"),
    ("runway", {"id": "task-1"}, "/tasks/task-1"),
    ("meshy", {"id": "task-1", "status": "PENDING", "output": None}, "/tasks/task-1"),
    ("tripo", {"code": 0, "data": {"task_id": "task-1"}}, "/tasks/task-1"),
    ("leonardo", {"generationId": "task-1", "apiCreditCost": 1}, "/v1/generations/task-1"),
    ("krea", {"job_id": "task-1", "status": "queued"}, "/jobs/task-1"),
    ("pixai", {"id": "task-1", "status": "waiting", "outputs": {"mediaUrls": []}}, "/task/task-1"),
    ("tensorart", {"job": {"id": "task-1", "status": "CREATED"}}, "/v1/jobs/task-1"),
])
def test_async_create_does_not_report_success(provider, response, poll):
    result = decode_media(InferenceRequest(provider, MEDIA_OPERATIONS[provider][0]), spec(provider), response)
    assert result.status == "queued" and not result.done
    assert result.job_id == "task-1"
    assert prepare_media_poll(result, spec(provider), {}).path == poll


@pytest.mark.parametrize("provider,response,uri", [
    ("replicate", {"id": "task-1", "status": "succeeded", "output": ["https://assets.test/out.png"]}, "https://assets.test/out.png"),
    ("runway", {"id": "task-1", "status": "SUCCEEDED", "output": ["https://assets.test/out.mp4"]}, "https://assets.test/out.mp4"),
    ("meshy", {"id": "task-1", "status": "SUCCEEDED", "input": {"image_url": "https://assets.test/input.png"}, "output": {"model_urls": {"glb": "https://assets.test/out.glb"}}, "consumed_credits": 30}, "https://assets.test/out.glb"),
    ("tripo", {"code": 0, "data": {"task_id": "task-1", "status": "success", "output": {"model_url": "https://assets.test/out.glb"}}}, "https://assets.test/out.glb"),
    ("leonardo", {"generations_by_pk": {"id": "task-1", "status": "COMPLETE", "generated_images": [{"url": "https://assets.test/out.png"}]}}, "https://assets.test/out.png"),
    ("recraft", {"credits": 10, "image": {"image_id": "asset-1", "url": "https://assets.test/out.svg"}}, "https://assets.test/out.svg"),
    ("krea", {"job_id": "task-1", "status": "completed", "result": {"urls": ["https://assets.test/out.png"]}}, "https://assets.test/out.png"),
    ("firefly", {"jobId": "task-1", "status": "succeeded", "result": {"outputs": [{"image": {"url": "https://assets.test/out.png"}}]}}, "https://assets.test/out.png"),
    ("pixai", {"id": "task-1", "status": "completed", "outputs": {"mediaUrls": ["https://assets.test/out.png"]}}, "https://assets.test/out.png"),
    ("tensorart", {"job": {"id": "task-1", "status": "SUCCESS", "successInfo": {"images": [{"url": "https://assets.test/out.png", "expiredIn": 3600}]}}}, "https://assets.test/out.png"),
])
def test_success_preserves_raw_and_extracts_only_output(provider, response, uri):
    previous = InferenceResult(provider, MEDIA_OPERATIONS[provider][0], job_id="task-1", status="running")
    result = decode_media_poll(previous, spec(provider), response)
    assert result.status == "succeeded" and result.output == response
    assert [a.uri for a in result.artifacts] == [uri]


def test_firefly_returned_urls_and_headers_survive_poll():
    request = InferenceRequest("firefly", "image_generation", inputs={"prompt": "test"})
    response = {"jobId": "urn:ff:task:1", "statusUrl": "https://firefly-api.adobe.io/v3/status/urn:ff:task:1", "cancelUrl": "https://firefly-api.adobe.io/v3/cancel/urn:ff:task:1"}
    result = decode_media(request, spec("firefly"), response)
    poll = prepare_media_poll(result, spec("firefly"), {"client_id": "public-client-id"})
    assert poll.path == response["statusUrl"]
    assert poll.headers == {"x-api-key": "public-client-id"}
    with pytest.raises(InvalidInputError):
        prepare_media(request, spec("firefly"), {})


def test_tripo_application_error_is_failure_even_on_http_success():
    previous = InferenceResult("tripo", "model_3d", job_id="task-1", status="running")
    result = decode_media_poll(previous, spec("tripo"), {"code": 2015, "message": "retired model"})
    assert result.status == "failed"
    expired = decode_media_poll(previous, spec("tripo"), {"code": 0, "data": {"status": "success", "files_expired": True}})
    assert expired.status == "succeeded" and not expired.artifacts
    assert expired.metadata["files_expired"] is True


def test_recraft_url_and_base64_shapes_and_invalid_base64():
    request = InferenceRequest("recraft", "image_generation")
    decoded = decode_media(request, spec("recraft"), {"data": [{"b64_json": "aW1hZ2U="}], "credits": 35})
    assert decoded.artifacts[0].data == b"image" and decoded.usage == {"credits": 35}
    with pytest.raises(SchemaViolationError):
        decode_media(request, spec("recraft"), {"data": [{"b64_json": "**invalid**"}]})
    with pytest.raises(CapabilityUnavailableError):
        prepare_media_poll(decoded, spec("recraft"), {})


@pytest.mark.parametrize("provider,method", [("replicate", "POST"), ("runway", "DELETE"), ("meshy", "DELETE"), ("tensorart", "DELETE")])
def test_cancel_does_not_delete_completed_outputs(provider, method):
    result = InferenceResult(provider, MEDIA_OPERATIONS[provider][0], status="queued", job_id="task-1")
    prepared = prepare_media_cancel(result, spec(provider), {})
    assert prepared is not None and prepared.method == method
    assert prepare_media_cancel(replace(result, status="succeeded"), spec(provider), {}) is None
    if provider == "meshy":
        assert prepare_media_cancel(replace(result, status="running"), spec(provider), {}) is None


@pytest.mark.parametrize("model", ["../secret", "owner//model", "https://evil.test/model", "owner/model?api_key=x", "owner/model#part"])
def test_model_endpoint_paths_cannot_change_destination(model):
    with pytest.raises(InvalidInputError):
        prepare_media(InferenceRequest("fal", "image_generation", model), spec("fal"), {})


def test_native_values_are_never_silently_overridden():
    with pytest.raises(InvalidInputError):
        prepare_media(InferenceRequest("runway", "image_generation", "selected", {"model": "other"}), spec("runway"), {})
    with pytest.raises(InvalidInputError):
        prepare_media(InferenceRequest("meshy", "model_3d", inputs={"prompt": "test"}), spec("meshy"), {})
    with pytest.raises(InvalidInputError):
        prepare_media(InferenceRequest("recraft", "image_edit"), spec("recraft"), {"endpoint": "/admin/delete"})
    with pytest.raises(CapabilityUnavailableError):
        prepare_media(InferenceRequest("pixai", "video_generation"), spec("pixai"), {})


def test_direct_files_are_rejected_when_an_api_requires_upload_references():
    file = InputFile("input.png", b"image", "image/png")
    with pytest.raises(InvalidInputError):
        prepare_media(InferenceRequest("meshy", "model_3d", files={"file": file}), spec("meshy"), {})
    request = InferenceRequest("recraft", "background_removal", files={"file": file})
    assert prepare_media(request, spec("recraft"), {}).files == {"file": file}


def test_unknown_task_status_and_malformed_response_are_not_success():
    request = InferenceRequest("krea", "image_generation")
    assert decode_media(request, spec("krea"), {"job_id": "task-1", "status": "new_state"}).status == "unknown"
    with pytest.raises(SchemaViolationError):
        decode_media(request, spec("krea"), b"not-json")
    assert decode_media(InferenceRequest("recraft", "image_generation"), spec("recraft"), {}).status == "unknown"


def test_poll_rejects_a_different_provider_job():
    result = InferenceResult("replicate", "image_generation", status="running", job_id="task-A")
    with pytest.raises(SchemaViolationError):
        decode_media_poll(result, spec("replicate"), {"id": "task-B", "status": "succeeded", "output": ["https://assets.test/other.png"]})
    firefly = InferenceResult("firefly", "image_generation", status="running", job_id="urn:ff:jobs:region:uuid")
    progress = decode_media_poll(firefly, spec("firefly"), {"jobId": "uuid", "status": "running"})
    assert progress.job_id == firefly.job_id and progress.status == "running"


def test_provider_identity_is_bound_in_public_codec_functions():
    request = InferenceRequest("fal", "image_generation", "fal-ai/example")
    result = InferenceResult("fal", "image_generation", status="queued", job_id="task-1")
    wrong = spec("replicate")
    for call in (
        lambda: prepare_media(request, wrong, {}),
        lambda: decode_media(request, wrong, {"id": "task-1"}),
        lambda: prepare_media_poll(result, wrong, {}),
        lambda: decode_media_poll(result, wrong, {"id": "task-1"}),
        lambda: prepare_media_cancel(result, wrong, {}),
    ):
        with pytest.raises(InvalidInputError):
            call()


def test_empty_fal_result_does_not_finish_successfully():
    result = InferenceResult("fal", "image_generation", status="running", job_id="task-1",
        metadata={"result_pending": True, "result_url": "https://queue.fal.run/result"})
    with pytest.raises(SchemaViolationError):
        decode_media_poll(result, spec("fal"), {})
