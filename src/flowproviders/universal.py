"""One explicit interface for hosted models, specialist jobs and local bridges."""

from __future__ import annotations

import copy
import re
import time
from urllib.parse import quote
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping

import httpx

from .audio_adapters import decode_audio, decode_audio_poll, prepare_audio, prepare_audio_cancel, prepare_audio_poll
from .catalog import access_routes, get_provider, list_providers
from .errors import CapabilityUnavailableError, DomainError, InvalidInputError, OperationCancelledError, OperationTimeoutError, ScopeDeniedError
from .general_adapters import decode_general, prepare_general
from .media_adapters import decode_media, decode_media_poll, prepare_media, prepare_media_cancel, prepare_media_poll
from .universal_transport import UniversalTransport, WireResponse, provider_root
from .universal_types import AccessPlan, Artifact, InferenceRequest, InferenceResult, PreparedRequest, ProviderModel, ProviderSpec, json_copy


class JobWaitTimeout(OperationTimeoutError):
    """Local waiting ended; result retains the remote job for later polling."""
    def __init__(self, result: InferenceResult):
        self.result = result
        super().__init__("Local job waiting timed out. The remote job may still be running; resume with poll or wait.")


class JobWaitCancelled(OperationCancelledError):
    """Local waiting stopped; no remote cancellation or refund is implied."""
    def __init__(self, result: InferenceResult):
        self.result = result
        super().__init__("Local waiting stopped. Use cancel explicitly if the provider supports remote cancellation.")


def _snapshot(request: InferenceRequest) -> InferenceRequest:
    if not isinstance(request, InferenceRequest):
        raise InvalidInputError("Use an InferenceRequest for universal inference.")
    return replace(request, inputs=dict(request.inputs), parameters=dict(request.parameters), files=dict(request.files))


class UniversalProviderClient:
    """Native codecs behind bounded, secret-aware transport.

    ``authorize`` is the application's existing disclosure/budget policy. It is
    called before every inference/job action and before credential resolution.
    It may raise to deny an action or return False; returning None permits it.
    This hook never equates a catalogue's free offer with live account credit.

    External handlers are host-owned integrations for official desktop/browser
    clients. Registering a handler is explicit; browser sessions are never
    scraped and consumer credentials are never exchanged for API keys.
    """

    def __init__(self, secret_resolver: Callable[[str], str | None] | None = None, *,
                 authorize: Callable[[InferenceRequest], Any] | None = None,
                 options: Mapping[str, Mapping[str, Any]] | None = None,
                 providers: tuple[ProviderSpec, ...] = (),
                 control_hosts: Mapping[str, tuple[str, ...]] | None = None,
                 external_handlers: Mapping[str, Callable[[InferenceRequest], InferenceResult]] | None = None,
                 client: httpx.Client | None = None):
        self._transport = UniversalTransport(secret_resolver, client=client)
        self._authorize = authorize
        self._options = json_copy(dict(options or {}))
        if not all(isinstance(value, dict) for value in self._options.values()):
            raise InvalidInputError("Provider options must be objects keyed by provider identity.")
        self._custom: dict[str, ProviderSpec] = {}
        self._control_hosts: dict[str, tuple[str, ...]] = {}
        builtin = {spec.id for spec in list_providers()}
        for spec in providers:
            if not isinstance(spec, ProviderSpec) or spec.id in builtin or spec.id in self._custom:
                raise InvalidInputError("Custom provider identities must be unique and must not replace built-in destinations.")
            self._custom[spec.id] = spec
        for identifier, hosts in (control_hosts or {}).items():
            spec = self.provider(identifier)
            if not isinstance(hosts, (list, tuple)) or len(hosts) > 16 or any(
                not isinstance(host, str) or not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?", host)
                or ".." in host for host in hosts
            ):
                raise InvalidInputError("Approved control hosts must be exact lowercase hostnames without wildcards, ports or paths.")
            self._control_hosts[spec.id] = tuple(hosts)
        canonical_options: dict[str, dict[str, Any]] = {}
        for identifier, value in self._options.items():
            canonical = self.provider(identifier).id
            if canonical in canonical_options:
                raise InvalidInputError("Provider options include duplicate aliases.")
            canonical_options[canonical] = value
        self._options = canonical_options
        self._handlers = dict(external_handlers or {})
        if not all(callable(handler) for handler in self._handlers.values()):
            raise InvalidInputError("External provider handlers must be callable.")

    def __enter__(self) -> UniversalProviderClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._transport.close()

    def provider(self, identifier: str) -> ProviderSpec:
        spec = self._custom.get(identifier) or get_provider(identifier)
        hosts = self._control_hosts.get(spec.id, ())
        return replace(spec, allowed_hosts=tuple(dict.fromkeys((*spec.allowed_hosts, *hosts)))) if hosts else spec

    def providers(self, operation: str | None = None, access: str | None = None) -> tuple[ProviderSpec, ...]:
        specs = (*list_providers(), *self._custom.values())
        if operation == "model_generation":
            operation = "model_3d"
        return tuple(sorted((s for s in specs if (operation is None or operation in s.operations)
            and (access is None or access == s.access)), key=lambda s: s.id))

    def access_routes(self) -> tuple[dict[str, Any], ...]:
        return access_routes()

    def adapter(self, provider: str) -> UniversalAdapter:
        return UniversalAdapter(self, self.provider(provider))

    def access_plan(self, provider: str) -> AccessPlan:
        spec = self.provider(provider)
        options = self._options.get(spec.id, {})
        native = spec.adapter not in {"external", "retired", "unavailable", "official_client", "compute", "browser_local", "unverified"}
        configured = bool(spec.base_url or options.get("endpoint_url")) and all(options.get(k) not in (None, "") for k in spec.required_options)
        executable = bool(spec.id in self._handlers or (native and configured and spec.operations))
        return AccessPlan(spec.id, spec.access, executable, spec.operations, spec.docs_url, spec.notes)

    def _approve(self, request: InferenceRequest) -> None:
        if self._authorize is None:
            raise ScopeDeniedError("An application disclosure/budget authorizer is required before inference.")
        fingerprint = request.fingerprint
        decision = self._authorize(request)
        if decision is False:
            raise ScopeDeniedError("The application denied this provider request.")
        if request.fingerprint != fingerprint:
            raise ScopeDeniedError("An authorizer must not mutate the approved provider request.")

    def _request(self, request: InferenceRequest) -> tuple[InferenceRequest, ProviderSpec, dict[str, Any]]:
        request = _snapshot(request)
        spec = self.provider(request.provider)
        if request.provider != spec.id:
            request = replace(request, provider=spec.id)
        if request.operation not in spec.operations:
            raise CapabilityUnavailableError("The provider profile does not implement this operation; inspect its access plan and documented capabilities.")
        options = copy.deepcopy(self._options.get(spec.id, {}))
        return request, spec, options

    @staticmethod
    def _prepared(request: InferenceRequest, spec: ProviderSpec, options: Mapping[str, Any]) -> PreparedRequest:
        if spec.adapter == "media":
            return prepare_media(request, spec, options)
        if spec.adapter == "audio":
            return prepare_audio(request, spec, options)
        if spec.adapter in {"gradio", "bridge"}:
            from .bridge_adapters import prepare_bridge
            return prepare_bridge(request, spec, options)
        return prepare_general(request, spec, options)

    @staticmethod
    def _decoded(request: InferenceRequest, spec: ProviderSpec, response: WireResponse, options: Mapping[str, Any]) -> InferenceResult:
        if spec.adapter == "media":
            result = decode_media(request, spec, response.body, response.content_type)
        elif spec.adapter == "audio":
            result = decode_audio(request, spec, response.body, response.content_type)
        elif spec.adapter in {"gradio", "bridge"}:
            from .bridge_adapters import decode_bridge
            result = decode_bridge(request, spec, response.body, response.content_type, options=options)
        else:
            result = decode_general(request, spec, response.body, response.content_type)
        return UniversalProviderClient._response_metadata(result, response)

    @staticmethod
    def _response_metadata(result: InferenceResult, response: WireResponse) -> InferenceResult:
        metadata = dict(result.metadata)
        metadata["http_status"] = response.status_code
        if response.headers:
            metadata["response_headers"] = dict(response.headers)
        return replace(result, metadata=metadata)

    def _mcp(self, spec: ProviderSpec, options: Mapping[str, Any], *, timeout: float = 120, max_bytes: int = 16 * 1024 * 1024):
        from .mcp_protocol import MCPProtocol
        def send(prepared: PreparedRequest):
            response = self._transport.send(spec, options, prepared, timeout=timeout, max_bytes=max_bytes)
            return response.body, response.headers, response.content_type
        return MCPProtocol(send, spec)

    def submit(self, request: InferenceRequest) -> InferenceResult:
        request, spec, options = self._request(request)
        if spec.id in self._handlers:
            self._approve(request)
            result = self._handlers[spec.id](request)
            if not isinstance(result, InferenceResult) or result.provider != spec.id or result.operation != request.operation:
                raise InvalidInputError("External handlers must return a result bound to the approved provider and operation.")
            return result
        if not self.access_plan(spec.id).executable:
            raise CapabilityUnavailableError("This is an external, retired or unconfigured access route. Read access_plan before choosing an executable backend.")
        # Prepare and validate an operation before touching credentials/network.
        if spec.adapter == "mcp":
            self._approve(request)
            return self._mcp(spec, options, timeout=request.timeout_seconds, max_bytes=request.max_response_bytes).call_tool(request)
        prepared = self._prepared(request, spec, options)
        self._approve(request)
        response = self._transport.send(spec, options, prepared,
            timeout=request.timeout_seconds, max_bytes=request.max_response_bytes)
        return self._decoded(request, spec, response, options)

    def _job(self, result: InferenceResult, action: str, *, timeout: float, max_bytes: int) -> tuple[ProviderSpec, dict[str, Any]]:
        if not isinstance(result, InferenceResult):
            raise InvalidInputError("Job actions require an InferenceResult.")
        spec = self.provider(result.provider)
        if result.provider != spec.id or result.operation not in spec.operations:
            raise InvalidInputError("Job identity does not match its provider profile.")
        request = InferenceRequest(spec.id, result.operation, result.model,
            inputs={"job_action": action, "job_id": result.job_id, "job_metadata": dict(result.metadata)},
            timeout_seconds=timeout, max_response_bytes=max_bytes)
        self._approve(request)
        return spec, copy.deepcopy(self._options.get(spec.id, {}))

    def poll(self, result: InferenceResult, *, timeout: float = 120, max_response_bytes: int = 16 * 1024 * 1024) -> InferenceResult:
        result = replace(result, metadata=dict(result.metadata), usage=dict(result.usage))
        if result.done:
            return result
        spec, options = self._job(result, "poll", timeout=timeout, max_bytes=max_response_bytes)
        if spec.adapter == "media":
            prepared = prepare_media_poll(result, spec, options)
            decode = decode_media_poll
        elif spec.adapter == "audio":
            prepared = prepare_audio_poll(result, spec, options)
            decode = decode_audio_poll
        elif spec.adapter in {"bridge", "gradio"}:
            from .bridge_adapters import prepare_bridge_poll, decode_bridge_poll
            prepared = prepare_bridge_poll(result, spec, options)
            decode = decode_bridge_poll
        elif spec.adapter == "reka" and result.operation == "video_upload" and result.job_id:
            prepared = PreparedRequest("GET", "/v2/videos/" + quote(result.job_id, safe=""))
            def decode(previous: InferenceResult, profile: ProviderSpec, body: Any) -> InferenceResult:
                decoded = decode_general(InferenceRequest(previous.provider, previous.operation, previous.model), profile, body)
                if decoded.job_id != previous.job_id:
                    raise InvalidInputError("Reka video identity changed during polling.")
                return decoded
        else:
            raise CapabilityUnavailableError("This adapter has no documented polling operation.")
        response = self._transport.send(spec, options, prepared, timeout=timeout, max_bytes=max_response_bytes)
        return self._response_metadata(decode(result, spec, response.body), response)

    def cancel(self, result: InferenceResult, *, timeout: float = 30) -> InferenceResult:
        result = replace(result, metadata=dict(result.metadata), usage=dict(result.usage))
        if result.done:
            return result
        spec, options = self._job(result, "cancel", timeout=timeout, max_bytes=1024 * 1024)
        if spec.adapter == "media":
            prepared = prepare_media_cancel(result, spec, options)
        elif spec.adapter == "audio":
            prepared = prepare_audio_cancel(result, spec, options)
        elif spec.adapter in {"bridge", "gradio"}:
            from .bridge_adapters import prepare_bridge_cancel
            prepared = prepare_bridge_cancel(result, spec, options)
        else:
            prepared = None
        if prepared is None:
            raise CapabilityUnavailableError("The provider has no supported remote cancellation for this job/state.")
        response = self._transport.send(spec, options, prepared, timeout=timeout, max_bytes=1024 * 1024)
        # An accepted cancellation is not proof the provider stopped billing.
        metadata = {**result.metadata, "cancellation_requested": True, "cancellation_response": response.body}
        return self._response_metadata(replace(result, metadata=metadata), response)

    def wait(self, result: InferenceResult, *, timeout: float = 600, poll_interval: float = 2,
             max_polls: int = 600, cancelled: Callable[[], bool] | None = None,
             on_update: Callable[[InferenceResult], None] | None = None,
             max_response_bytes: int = 16 * 1024 * 1024) -> InferenceResult:
        if type(timeout) not in (int, float) or not 0.1 <= timeout <= 86400 or type(poll_interval) not in (int, float) or not 0 <= poll_interval <= 30 or type(max_polls) is not int or not 1 <= max_polls <= 10000:
            raise InvalidInputError("Invalid bounded polling policy.")
        deadline = time.monotonic() + timeout
        for _ in range(max_polls):
            if result.done:
                return result
            if cancelled is not None and cancelled():
                raise JobWaitCancelled(result)
            remaining = deadline - time.monotonic()
            if remaining < 0.1:
                raise JobWaitTimeout(result)
            retry_after = str(result.metadata.get("response_headers", {}).get("retry-after", ""))
            delay = max(poll_interval, int(retry_after) if retry_after.isdigit() else 0,
                        5 if result.provider in {"runway", "meshy"} else 0)
            if result.metadata.get("result_pending"):
                delay = 0
            pause_until = time.monotonic() + min(delay, remaining)
            while time.monotonic() < pause_until:
                if cancelled is not None and cancelled():
                    raise JobWaitCancelled(result)
                time.sleep(min(0.5, max(0, pause_until - time.monotonic())))
            remaining = deadline - time.monotonic()
            if remaining < 0.1:
                raise JobWaitTimeout(result)
            try:
                result = self.poll(result, timeout=min(120, remaining), max_response_bytes=max_response_bytes)
            except DomainError as error:
                # Preserve the paid job handle on network/protocol failures.
                error.result = result
                raise
            if on_update:
                on_update(result)
            if result.done:
                return result
        raise JobWaitTimeout(result)

    def run(self, request: InferenceRequest, **wait_options: Any) -> InferenceResult:
        result = self.submit(request)
        wait_options.setdefault("max_response_bytes", request.max_response_bytes)
        if result.metadata.get("delivery") in {"callback", "webhook"}:
            return result
        return result if result.done else self.wait(result, **wait_options)

    def list_models(self, provider: str, *, max_models: int = 10000, max_pages: int = 20) -> tuple[ProviderModel, ...]:
        spec = self.provider(provider)
        options = self._options.get(spec.id, {})
        if not spec.catalog_path:
            if spec.adapter == "ollama":
                path = "/api/tags"
            else:
                raise CapabilityUnavailableError("This provider has no registered model-list endpoint; use its documented catalogue.")
        else:
            path = spec.catalog_path
        if type(max_models) is not int or not 1 <= max_models <= 10000 or type(max_pages) is not int or not 1 <= max_pages <= 100:
            raise InvalidInputError("Invalid model discovery bounds.")
        result: list[ProviderModel] = []
        params: dict[str, Any] = {}
        seen_pages: set[str] = set()
        for _ in range(max_pages):
            headers = {"anthropic-version": "2023-06-01"} if spec.adapter == "anthropic" else {}
            response = self._transport.send(spec, options, PreparedRequest("GET", path, params=params, headers=headers), max_bytes=4 * 1024 * 1024)
            body = response.body
            if not isinstance(body, dict):
                raise InvalidInputError("Model catalogue must be a JSON object.")
            records = body.get("models", body.get("data", []))
            if not isinstance(records, list):
                raise InvalidInputError("Model catalogue records must be an array.")
            for record in records:
                if not isinstance(record, dict):
                    continue
                model = record.get("id", record.get("name", record.get("model")))
                if not isinstance(model, str) or not model or len(model) > 512:
                    continue
                if spec.adapter == "gemini":
                    model = model.removeprefix("models/")
                name = record.get("displayName", record.get("display_name", model))
                # Protocol support does not prove a particular model's capability.
                result.append(ProviderModel(spec.id, model, name if isinstance(name, str) else model,
                    metadata={"provider_record": record, "capabilities_verified": False}))
                if len(result) >= max_models:
                    return tuple(result)
            cursor = body.get("nextPageToken")
            if cursor:
                params = {"pageToken": cursor}
            elif body.get("has_more") and body.get("last_id"):
                cursor = body["last_id"]
                params = {"after_id": cursor}
            else:
                return tuple(result)
            if not isinstance(cursor, str) or cursor in seen_pages or len(cursor) > 2048:
                raise InvalidInputError("Invalid model catalogue pagination.")
            seen_pages.add(cursor)
        return tuple(result)

    def list_tools(self, provider: str) -> tuple[dict[str, Any], ...]:
        spec = self.provider(provider)
        if spec.adapter != "mcp":
            raise CapabilityUnavailableError("Tool discovery requires an official MCP provider.")
        return tuple(self._mcp(spec, self._options.get(spec.id, {})).list_tools())

    def call_tool(self, provider: str, name: str, arguments: Mapping[str, Any], **request_options: Any) -> InferenceResult:
        return self.submit(InferenceRequest(provider, "tool_call", inputs={"name": name, "arguments": dict(arguments)}, **request_options))

    def download(self, artifact: Artifact, destination: str | Path, **options: Any) -> Path:
        return self._transport.download(artifact, destination, **options)


@dataclass(frozen=True, slots=True)
class UniversalAdapter:
    client: UniversalProviderClient
    spec: ProviderSpec

    @property
    def capabilities(self) -> tuple[str, ...]:
        return self.spec.operations

    def submit(self, operation: str, model: str = "", **options: Any) -> InferenceResult:
        return self.client.submit(InferenceRequest(self.spec.id, operation, model, **options))

    def run(self, operation: str, model: str = "", *, wait_options: Mapping[str, Any] | None = None, **options: Any) -> InferenceResult:
        return self.client.run(InferenceRequest(self.spec.id, operation, model, **options), **dict(wait_options or {}))

    def list_models(self, **options: Any) -> tuple[ProviderModel, ...]:
        return self.client.list_models(self.spec.id, **options)

    def list_tools(self) -> tuple[dict[str, Any], ...]:
        return self.client.list_tools(self.spec.id)

    def call_tool(self, name: str, arguments: Mapping[str, Any], **options: Any) -> InferenceResult:
        return self.client.call_tool(self.spec.id, name, arguments, **options)
