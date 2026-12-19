"""Pure request/result codecs for documented image, video and 3D APIs.

Models retain their native input schemas. These functions never make requests,
resolve credentials, download artifacts, retry submissions or spend credits.
Provider paths are relative to the API roots in the provider catalogue.

Contracts were checked against the providers' official documentation on
2026-12-19. In particular, Meshy uses its shared v2 tasks resource and Tripo
uses v3; free web credits are not treated as REST API credentials or balances.
"""

from __future__ import annotations

import base64
import binascii
import mimetypes
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote, urlsplit

from .errors import CapabilityUnavailableError, InvalidInputError, SchemaViolationError
from .universal_types import Artifact, InferenceRequest, InferenceResult, PreparedRequest, ProviderSpec

_MODEL_MEDIA = (
    "image_generation", "image_edit", "image_upscale", "background_removal",
    "video_generation", "model_3d", "audio_generation", "music_generation",
    "text_to_speech", "speech_to_text",
)
MEDIA_OPERATIONS: dict[str, tuple[str, ...]] = {
    "fal": _MODEL_MEDIA,
    "replicate": _MODEL_MEDIA,
    "krea": _MODEL_MEDIA,
    "runway": ("image_generation", "video_generation", "image_upscale"),
    "meshy": ("model_3d",),
    "tripo": ("model_3d",),
    "leonardo": tuple(op for op in _MODEL_MEDIA if op != "speech_to_text"),
    "recraft": ("image_generation", "image_edit", "image_upscale", "background_removal"),
    "firefly": ("image_generation", "image_edit"),
    "pixai": ("image_generation",),
    "tensorart": ("image_generation", "video_generation"),
}

_RECRAFT_PATHS = {
    "image_generation": {"/images/generations", "/images/generations/raster", "/images/generations/vector"},
    "image_edit": {
        "/images/imageToImage", "/images/inpaint", "/images/outpaint",
        "/images/replaceBackground", "/images/generateBackground",
        "/images/eraseRegion", "/images/variateImage", "/images/vectorize",
    },
    "image_upscale": {"/images/crispUpscale", "/images/creativeUpscale", "/images/enhance"},
    "background_removal": {"/images/removeBackground"},
}
_RECRAFT_UTILITIES = {
    "/images/vectorize", "/images/eraseRegion", "/images/removeBackground",
    "/images/crispUpscale", "/images/creativeUpscale", "/images/enhance",
}


def _family(spec: ProviderSpec) -> str:
    family = spec.adapter if spec.adapter in MEDIA_OPERATIONS else spec.id
    if family not in MEDIA_OPERATIONS:
        raise CapabilityUnavailableError("No documented media codec for this provider.")
    return family


def _check_identity(identity: InferenceRequest | InferenceResult, spec: ProviderSpec) -> None:
    if identity.provider != spec.id:
        raise InvalidInputError("Request or result provider must match its provider specification.")


def _endpoint(options: Mapping[str, Any], default: str, allowed: set[str]) -> str:
    path = options.get("endpoint", default)
    if not isinstance(path, str) or path not in allowed:
        raise InvalidInputError("Select a documented endpoint for this operation.")
    return path


def _model_path(value: str) -> str:
    if not value or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", p) or p in {".", ".."} for p in value.split("/")):
        raise InvalidInputError("A provider model path with ordinary path segments is required.")
    return value


def _model(body: dict[str, Any], request: InferenceRequest, key: str = "model", *, required: bool = False) -> None:
    if request.model:
        if key in body and body[key] != request.model:
            raise InvalidInputError("Native model and selected model must agree.")
        body[key] = request.model
    if required and not body.get(key):
        raise InvalidInputError("This operation requires an explicit model identifier.")


def _headers(family: str, options: Mapping[str, Any]) -> dict[str, str]:
    if family == "runway":
        return {"X-Runway-Version": "2024-11-06"}
    if family == "firefly":
        client_id = options.get("client_id")
        if not isinstance(client_id, str) or not client_id or any(c in client_id for c in "\r\n"):
            raise InvalidInputError("Firefly requires the Adobe project client_id option.")
        return {"x-api-key": client_id}
    return {}


def prepare_media(request: InferenceRequest, spec: ProviderSpec, options: Mapping[str, Any]) -> PreparedRequest:
    """Prepare a native media submission without choosing paid model defaults.

    ``options['endpoint']`` selects only a documented endpoint from an allowlist.
    Most requests take provider-native JSON. Replicate accepts either a complete
    ``input`` envelope or bare model input; Leonardo accepts either a complete
    ``parameters`` envelope or bare model parameters. TensorArt takes stages.
    """
    _check_identity(request, spec)
    family = _family(spec)
    if request.operation not in MEDIA_OPERATIONS[family]:
        raise CapabilityUnavailableError("This media operation is not supported by the provider codec.")
    body = request.payload()
    headers = _headers(family, options)
    params = None
    if request.files and family != "recraft":
        raise InvalidInputError("This API expects uploaded file references, URLs or data URLs in native JSON.")

    if family == "fal":
        path = "/" + _model_path(request.model)
        if options.get("fal_webhook"):
            params = {"fal_webhook": options["fal_webhook"]}
    elif family == "replicate":
        # The outer keys belong to predictions, while arbitrary input fields
        # belong to the selected model. Preserve an explicit envelope verbatim.
        outer_keys = {"version", "webhook", "webhook_events_filter"}
        if "input" not in body:
            outer = {key: body.pop(key) for key in tuple(body) if key in outer_keys}
            body = {"input": body, **outer}
        if ":" in request.model:
            name, version = request.model.rsplit(":", 1)
            _model_path(name)
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", version):
                raise InvalidInputError("Invalid Replicate model version.")
            selected = name + ":" + version
            if "version" in body and body["version"] not in {version, selected}:
                raise InvalidInputError("Native and selected Replicate versions must agree.")
            body["version"] = selected
            path = "/predictions"
        elif body.get("version"):
            path = "/predictions"
        else:
            name = _model_path(request.model)
            if len(name.split("/")) != 2:
                raise InvalidInputError("Replicate models require owner/name or owner/name:version.")
            path = "/models/" + name + "/predictions"
        wait = options.get("wait_seconds")
        if wait is not None:
            if type(wait) is not int or not 1 <= wait <= 60:
                raise InvalidInputError("Replicate wait_seconds must be between 1 and 60.")
            headers["Prefer"] = f"wait={wait}"
    elif family == "runway":
        choices = {
            "image_generation": {"/text_to_image"},
            "image_upscale": {"/image_upscale"},
            "video_generation": {"/image_to_video", "/text_to_video", "/video_to_video"},
        }
        default = (
            "/text_to_image" if request.operation == "image_generation" else
            "/image_upscale" if request.operation == "image_upscale" else
            "/image_to_video" if "promptImage" in body else "/text_to_video"
        )
        path = _endpoint(options, default, choices[request.operation])
        _model(body, request, required=True)
    elif family == "meshy":
        default = "/multi-image-to-3d" if "image_urls" in body else "/image-to-3d" if "image_url" in body else "/text-to-3d"
        path = _endpoint(options, default, {"/text-to-3d", "/image-to-3d", "/multi-image-to-3d"})
        _model(body, request, "ai_model")
        if "mode" not in body and body.get("should_texture", True) and not body.get("texture_model"):
            raise InvalidInputError("Meshy textured 3D generation requires texture_model; use should_texture=false for geometry only.")
    elif family == "tripo":
        default = "/generation/image-to-model" if "input" in body else "/generation/text-to-model"
        path = _endpoint(options, default, {
            "/generation/text-to-model", "/generation/image-to-model", "/generation/multiview-to-model",
        })
        _model(body, request, required=True)
    elif family == "leonardo":
        path = "/v2/generations"
        if "parameters" not in body:
            public = {"public": body.pop("public")} if "public" in body else {}
            body = {"parameters": body, **public}
        _model(body, request, required=True)
    elif family == "recraft":
        default = {
            "image_generation": "/images/generations", "image_edit": "/images/imageToImage",
            "image_upscale": "/images/crispUpscale", "background_removal": "/images/removeBackground",
        }[request.operation]
        path = _endpoint(options, default, _RECRAFT_PATHS[request.operation])
        if path not in _RECRAFT_UTILITIES:
            _model(body, request)
        if body.get("response_format") == "multipart":
            raise CapabilityUnavailableError("Use Recraft URL or b64_json results; multipart output is not decoded by this codec.")
        # The wire transport handles flat multipart fields. Nested controls must
        # use JSON and image/data URLs, as required by Recraft's documentation.
        if request.files and any(isinstance(v, (dict, list)) for v in body.values()):
            raise InvalidInputError("Nested Recraft parameters require JSON with image URLs or data URLs.")
    elif family == "krea":
        model = _model_path(request.model)
        if len(model.split("/")) < 3:
            raise InvalidInputError("Krea requires a modality/vendor/model path from its model reference.")
        path = "/generate/" + model
    elif family == "firefly":
        paths = {
            "image_generation": {"/v3/images/generate-async"},
            "image_edit": {
                "/v3/images/fill-async", "/v3/images/expand-async",
                "/v3/images/generate-similar-async", "/v3/images/generate-object-composite-async",
            },
        }
        if request.operation == "image_edit" and "endpoint" not in options:
            raise InvalidInputError("Choose the Firefly fill, expand, similar or composite endpoint explicitly.")
        path = _endpoint(options, "/v3/images/generate-async", paths[request.operation])
        if request.model:
            headers["x-model-version"] = request.model
    elif family == "pixai":
        path = "/image/create"
        _model(body, request, "modelVersionId", required=True)
    else:  # Tensor.Art TAMS
        path = "/v1/jobs"
        stages = body.get("stages")
        if not isinstance(stages, list) or not stages:
            raise InvalidInputError("TensorArt requires native nonempty stages and a unique requestId.")
        if not body.get("requestId") and not body.get("request_id"):
            raise InvalidInputError("TensorArt requires a caller-supplied unique requestId.")
        if request.model:
            diffusions = [s.get("diffusion") for s in stages if isinstance(s, dict) and isinstance(s.get("diffusion"), dict)]
            if not diffusions:
                raise InvalidInputError("A selected TensorArt model requires a diffusion stage.")
            for diffusion in diffusions:
                field = "sd_model" if "sd_model" in diffusion else "sdModel"
                _model(diffusion, request, field)
    return PreparedRequest("POST", path, json=body, params=params, headers=headers, files=dict(request.files))


def _state(value: Any, family: str) -> str:
    text = str(value).lower() if value is not None else ""
    if text in {"succeeded", "success", "complete", "completed"}:
        return "succeeded"
    if text in {"failed", "error", "banned", "expired"}:
        return "failed"
    if text in {"canceled", "cancelled"}:
        return "cancelled"
    if text in {"in_progress", "processing", "running"}:
        return "running"
    if text in {"pending", "in_queue", "queued", "starting", "waiting", "created", "throttled"}:
        return "queued"
    return "unknown"


def _kind(operation: str) -> str:
    if operation.startswith("image_") or operation == "background_removal":
        return "image"
    if operation in {"audio_generation", "music_generation", "text_to_speech"}:
        return "audio"
    if operation == "video_generation":
        return "video"
    if operation == "model_3d":
        return "model_3d"
    return "file"


def _artifacts(value: Any, operation: str) -> tuple[Artifact, ...]:
    """Extract returned files from an output subtree, never request inputs."""
    found: list[Artifact] = []
    seen: set[str] = set()

    def visit(item: Any, hint: str = "", mime: str | None = None, depth: int = 0) -> None:
        if depth > 16 or len(found) >= 256:
            return
        if isinstance(item, list):
            for child in item:
                visit(child, hint, mime, depth + 1)
        elif isinstance(item, dict):
            own_mime = item.get("content_type") or item.get("contentType") or item.get("mime_type") or mime
            for key, child in item.items():
                if key == "b64_json" and isinstance(child, str):
                    try:
                        data = base64.b64decode(child, validate=True)
                    except (binascii.Error, ValueError):
                        raise SchemaViolationError("The provider returned invalid base64 image data.") from None
                    found.append(Artifact(data=data, mime_type=own_mime, kind="image"))
                elif key not in {"input", "inputs", "parameters", "prompt", "logs", "error", "errors"}:
                    visit(child, key, own_mime, depth + 1)
        elif isinstance(item, str) and item.startswith(("https://", "http://")) and item not in seen:
            # This function is only called on provider output sections. Signed
            # URLs need not have file extensions, so retain those too.
            seen.add(item)
            guessed = mimetypes.guess_type(urlsplit(item).path)[0]
            media_type = mime if isinstance(mime, str) else guessed
            kind = _kind(operation)
            if media_type and media_type.split("/", 1)[0] in {"image", "audio", "video"}:
                kind = media_type.split("/", 1)[0]
            elif any(x in hint.lower() for x in ("thumbnail", "rendered_image", "image")):
                kind = "image"
            elif "video" in hint.lower() or hint == "motionMP4URL":
                kind = "video"
            elif "audio" in hint.lower():
                kind = "audio"
            elif hint in {"glb", "gltf", "fbx", "obj", "stl", "model_url"}:
                kind = "model_3d"
            found.append(Artifact(uri=item, mime_type=media_type, kind=kind))

    visit(value)
    return tuple(found)


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _id(value: Any) -> str | None:
    return str(value) if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value) else None


def _result(identity: InferenceRequest | InferenceResult, response: dict[str, Any] | bytes, *,
            status: str, job_id: str | None = None, artifacts: tuple[Artifact, ...] = (),
            metadata: dict[str, Any] | None = None, usage: dict[str, Any] | None = None) -> InferenceResult:
    return InferenceResult(
        provider=identity.provider, operation=identity.operation, model=identity.model,
        status=status, job_id=job_id, output=response, artifacts=artifacts,
        usage=usage or {}, metadata=metadata or {},
    )


def _decode(identity: InferenceRequest | InferenceResult, spec: ProviderSpec, response: dict[str, Any],
            previous: InferenceResult | None = None) -> InferenceResult:
    _check_identity(identity, spec)
    family = _family(spec)
    metadata = dict(previous.metadata) if previous else {}
    job_id = previous.job_id if previous else None
    usage = dict(previous.usage) if previous else {}
    state = "unknown"
    output_files: Any = None

    if family == "fal":
        for source, target in (("status_url", "poll_url"), ("response_url", "result_url"), ("cancel_url", "cancel_url")):
            if isinstance(response.get(source), str):
                metadata[target] = response[source]
        job_id = _id(response.get("request_id")) or job_id
        if previous and previous.metadata.get("result_pending"):
            if not response:
                raise SchemaViolationError("The fal result endpoint returned an empty object.")
            metadata.pop("result_pending", None)
            state = "failed" if response.get("error") or response.get("error_type") else "succeeded"
            output_files = response if state == "succeeded" else None
        else:
            state = _state(response.get("status"), family)
            if response.get("error") or response.get("error_type"):
                state = "failed"
            elif state == "succeeded":
                # Queue completion and successful output retrieval are separate.
                if not metadata.get("result_url"):
                    raise SchemaViolationError("Completed fal task omitted its result URL.")
                metadata["result_pending"] = True
                state = "running"
            elif state == "unknown" and job_id and not previous:
                state = "queued"
    elif family == "replicate":
        job_id = _id(response.get("id")) or job_id
        state = _state(response.get("status"), family)
        urls = _mapping(response.get("urls"))
        for source, target in (("get", "poll_url"), ("cancel", "cancel_url")):
            if isinstance(urls.get(source), str):
                metadata[target] = urls[source]
        output_files = response.get("output") if state == "succeeded" else None
        usage.update(_mapping(response.get("metrics")))
    elif family == "runway":
        job_id = _id(response.get("id")) or job_id
        state = _state(response.get("status"), family)
        if state == "unknown" and job_id and not previous and not response.get("status"):
            state = "queued"
        output_files = response.get("output") if state == "succeeded" else None
        usage.update(_mapping(response.get("cost")))
        if "estimatedCost" in response:
            usage["estimated_cost"] = response["estimatedCost"]
    elif family == "meshy":
        job_id = _id(response.get("id")) or job_id
        state = _state(response.get("status"), family)
        output_files = response.get("output") if state == "succeeded" else None
        for key in ("expires_at", "progress", "preceding_tasks"):
            if key in response:
                metadata[key] = response[key]
        if "consumed_credits" in response:
            usage["consumed_credits"] = response["consumed_credits"]
    elif family == "tripo":
        data = _mapping(response.get("data"))
        job_id = _id(data.get("task_id")) or job_id
        state = _state(data.get("status"), family)
        if response.get("code", 0) != 0:
            state = "failed"
        elif state == "unknown" and job_id and not previous and not data.get("status"):
            state = "queued"
        output_files = data.get("output") if state == "succeeded" else None
        for key in ("files_expired", "files_expire_at", "progress"):
            if key in data:
                metadata[key] = data[key]
    elif family == "leonardo":
        data = _mapping(response.get("generations_by_pk"))
        # V2 creation returns generationId; v1 reads return generations_by_pk.
        job_id = _id(response.get("generationId")) or _id(data.get("id")) or job_id
        state = _state(data.get("status", response.get("status")), family)
        if state == "unknown" and job_id and not previous and not data:
            state = "queued"
        if state == "succeeded":
            output_files = data.get("generated_images", data.get("results"))
        if "apiCreditCost" in response:
            usage["api_credit_cost"] = response["apiCreditCost"]
    elif family == "recraft":
        state = "failed" if response.get("error") else "succeeded" if "data" in response or "image" in response else "unknown"
        output_files = response.get("data", response.get("image")) if state == "succeeded" else None
        if "credits" in response:
            usage["credits"] = response["credits"]
    elif family == "krea":
        job_id = _id(response.get("job_id")) or job_id
        state = _state(response.get("status"), family)
        if state == "unknown" and job_id and not previous and not response.get("status"):
            state = "queued"
        output_files = response.get("result") if state == "succeeded" else None
    elif family == "firefly":
        job_id = _id(response.get("jobId")) or job_id
        state = _state(response.get("status"), family)
        for source, target in (("statusUrl", "poll_url"), ("cancelUrl", "cancel_url")):
            if isinstance(response.get(source), str):
                metadata[target] = response[source]
        if state == "unknown" and job_id and not previous and not response.get("status"):
            state = "queued"
        output_files = _mapping(response.get("result")).get("outputs") if state == "succeeded" else None
    elif family == "pixai":
        job_id = _id(response.get("id")) or job_id
        state = _state(response.get("status"), family)
        output_files = _mapping(response.get("outputs")).get("mediaUrls") if state == "succeeded" else None
    elif family == "tensorart":
        job = _mapping(response.get("job"))
        job_id = _id(job.get("id")) or job_id
        state = _state(job.get("status"), family)
        output_files = job.get("successInfo") if state == "succeeded" else None
        if "credits" in job:
            usage["credits"] = job["credits"]

    if state not in {"failed", "cancelled"} and (response.get("error") or response.get("errors")):
        state, output_files = "failed", None
    if previous and previous.job_id and job_id and previous.job_id != job_id:
        # Firefly's documented in-progress example abbreviates the URN to its
        # final UUID. Retain the original identifier when that is all it changed.
        firefly_abbreviation = family == "firefly" and (
            previous.job_id.startswith("urn:ff:jobs:") and previous.job_id.rsplit(":", 1)[-1] == job_id
            or job_id.startswith("urn:ff:jobs:") and job_id.rsplit(":", 1)[-1] == previous.job_id
        )
        if not firefly_abbreviation:
            raise SchemaViolationError("Provider task response does not match the requested task identifier.")
        job_id = previous.job_id
    artifacts = _artifacts(output_files, identity.operation) if output_files is not None else ()
    return _result(identity, response, status=state, job_id=job_id, artifacts=artifacts, metadata=metadata, usage=usage)


def decode_media(request: InferenceRequest, spec: ProviderSpec, response: dict[str, Any] | bytes,
                 content_type: str = "application/json") -> InferenceResult:
    """Normalize a submission response, retaining its complete provider payload."""
    if not isinstance(response, dict):
        raise SchemaViolationError("This media API requires a JSON object response.")
    return _decode(request, spec, response)


def prepare_media_poll(result: InferenceResult, spec: ProviderSpec, options: Mapping[str, Any]) -> PreparedRequest:
    _check_identity(result, spec)
    family = _family(spec)
    if family == "recraft":
        raise CapabilityUnavailableError("Recraft image operations are synchronous.")
    if family == "fal" and result.metadata.get("result_pending"):
        path = result.metadata.get("result_url")
    else:
        path = result.metadata.get("poll_url")
    if not path:
        if not result.job_id:
            raise InvalidInputError("Polling requires a provider task identifier or returned status URL.")
        task = quote(result.job_id, safe="")
        routes = {
            "replicate": "/predictions/", "runway": "/tasks/", "meshy": "/tasks/",
            "tripo": "/tasks/", "leonardo": "/v1/generations/", "krea": "/jobs/",
            "pixai": "/task/", "tensorart": "/v1/jobs/",
        }
        if family not in routes:
            raise SchemaViolationError("Provider response omitted its required status URL.")
        path = routes[family] + task
    if not isinstance(path, str):
        raise SchemaViolationError("Provider returned an invalid task URL.")
    return PreparedRequest("GET", path, headers=_headers(family, options))


def decode_media_poll(previous: InferenceResult, spec: ProviderSpec, response: dict[str, Any]) -> InferenceResult:
    if not isinstance(response, dict):
        raise SchemaViolationError("This media API requires a JSON object task response.")
    return _decode(previous, spec, response, previous)


def prepare_media_cancel(result: InferenceResult, spec: ProviderSpec, options: Mapping[str, Any]) -> PreparedRequest | None:
    """Return only verified cancellation operations, never delete finished jobs."""
    _check_identity(result, spec)
    family = _family(spec)
    if result.done:
        return None
    path = result.metadata.get("cancel_url")
    if family == "fal":
        return PreparedRequest("PUT", path) if isinstance(path, str) and path else None
    if not result.job_id:
        return None
    task = quote(result.job_id, safe="")
    if family == "replicate":
        return PreparedRequest("POST", path or f"/predictions/{task}/cancel")
    if family == "runway":
        return PreparedRequest("DELETE", f"/tasks/{task}", headers=_headers(family, options))
    if family == "meshy" and result.status == "queued":
        # Deleting PENDING cancels/refunds; IN_PROGRESS cannot be deleted.
        return PreparedRequest("DELETE", f"/tasks/{task}")
    if family == "tensorart":
        return PreparedRequest("DELETE", f"/v1/jobs/{task}")
    return None
