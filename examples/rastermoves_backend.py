"""Application-side media boundary for RasterMoves and other DanceFlow tools.

Use at the whole-image/video job boundary. The caller supplies its authorization
policy, credential resolver, durable journal and native model settings. This
example does not import or modify an installed RasterMoves instance.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

from flowproviders import InferenceRequest, InferenceResult, UniversalProviderClient
from flowproviders.errors import DomainError, InvalidInputError


class FlowProvidersMediaBackend:
    def __init__(self, client: UniversalProviderClient,
                 persist_job: Callable[[dict[str, Any]], None], *,
                 artifact_hosts: tuple[str, ...]):
        self.client = client
        self.persist_job = persist_job
        self.artifact_hosts = artifact_hosts

    def submit(self, request: InferenceRequest) -> InferenceResult:
        """Persist immediately so a UI/process restart cannot duplicate a job."""
        if request.operation not in {
            "image_generation", "image_edit", "image_upscale", "background_removal",
            "video_generation", "model_3d",
        }:
            raise InvalidInputError("Choose a supported media operation.")
        result = self.client.submit(request)
        self.persist_job(result.to_dict(include_data=True))
        return result

    def resume(self, saved: Mapping[str, Any], *, timeout: float = 600,
               cancelled: Callable[[], bool] | None = None) -> InferenceResult:
        result = InferenceResult.from_dict(saved)
        try:
            result = self.client.wait(result, timeout=timeout, cancelled=cancelled,
                on_update=lambda update: self.persist_job(update.to_dict(include_data=True)))
        except DomainError as error:
            self.persist_job(getattr(error, "result", result).to_dict(include_data=True))
            raise
        self.persist_job(result.to_dict(include_data=True))
        return result

    def save_artifact(self, result: InferenceResult, destination: Path, *, index: int = 0) -> Path:
        if result.status != "succeeded" or not 0 <= index < len(result.artifacts):
            raise InvalidInputError("Select an artifact from a successful media result.")
        return self.client.download(result.artifacts[index], destination,
                                    allowed_hosts=self.artifact_hosts)


def fal_image_request(model_endpoint: str, prompt: str, *, native_parameters: Mapping[str, Any]) -> InferenceRequest:
    """Preserve exact selected-model controls, including documented LoRA fields.

    A supporting model may accept a `loras` array, image_url, mask_url, seed,
    strength or image_size. Obtain that exact endpoint's native input schema and
    map the application UI controls before authorization and submission.
    """
    return InferenceRequest("fal", "image_generation", model_endpoint,
                            inputs={"prompt": prompt}, parameters=native_parameters)
