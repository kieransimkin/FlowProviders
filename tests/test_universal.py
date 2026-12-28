from __future__ import annotations

import base64
import json
from dataclasses import replace

import httpx
import pytest

from flowproviders import (
    Artifact, InferenceRequest, InferenceResult, InputFile, JobWaitCancelled,
    JobWaitTimeout, ProviderAPIError, ProviderConfiguration, ProviderSpec,
    UniversalProviderClient, configuration_schema,
)
from flowproviders.cli import main, request_from_document
from flowproviders.errors import CapabilityUnavailableError, InvalidInputError, ScopeDeniedError
from flowproviders.universal_transport import endpoint_url
from flowproviders.catalog import get_provider


def client(handler, *, authorize=lambda request: None, resolver=lambda ref: "test-credential", **kwargs):
    return UniversalProviderClient(resolver, authorize=authorize,
        client=httpx.Client(transport=httpx.MockTransport(handler),
            headers={"Authorization": "injected-client-secret"}, cookies={"session": "private"}), **kwargs)


def test_authorization_precedes_secret_and_network():
    calls = []
    c = client(lambda request: calls.append("network"), authorize=None,
        resolver=lambda reference: calls.append("secret"))
    with pytest.raises(ScopeDeniedError):
        c.submit(InferenceRequest("groq", "chat", "chosen-model", inputs={"prompt": "hello"}))
    assert calls == []


def test_explicit_denial_and_mutating_authorizer_cannot_dispatch():
    for authorize in (lambda r: False, lambda r: r.inputs.update(prompt="changed")):
        c = client(lambda r: pytest.fail("dispatched"), authorize=authorize,
            resolver=lambda ref: pytest.fail("resolved secret"))
        with pytest.raises(ScopeDeniedError):
            c.submit(InferenceRequest("groq", "chat", "chosen-model", inputs={"prompt": "hello"}))


def test_native_chat_preserves_tools_and_completion_limit():
    def handler(request):
        body = json.loads(request.content)
        assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-credential"
        assert "cookie" not in request.headers
        assert body["max_completion_tokens"] == 123
        assert "max_tokens" not in body
        assert body["tools"][0]["function"]["name"] == "inspect"
        return httpx.Response(200, json={"choices": [], "usage": {"total_tokens": 8}})
    source = {"prompt": "hello"}
    request = InferenceRequest("groq", "chat", "chosen-model", inputs=source,
        parameters={"max_completion_tokens": 123, "tools": [{"type": "function", "function": {"name": "inspect"}}]})
    source["prompt"] = "mutated outside request"
    assert request.inputs["prompt"] == "hello"
    assert client(handler).submit(request).usage["total_tokens"] == 8


@pytest.mark.parametrize("url", [
    "https://evil.invalid/v1/predictions/job", "https://api.replicate.com/other/job",
    "https://api.replicate.com/v1/../other", "https://api.replicate.com/v1/%252e%252e/other",
    "https://api.replicate.com.evil.invalid/v1/job", "https://user:pass@api.replicate.com/v1/job",
    "//evil.invalid/path", "/%2e%2e/other", "/bad\\path",
])
def test_poll_url_cannot_escape_origin_or_root(url):
    with pytest.raises((ScopeDeniedError, InvalidInputError)):
        endpoint_url(get_provider("replicate"), {}, url)


def test_poll_handle_is_snapshotted_before_authorization():
    original = InferenceResult("replicate", "image_generation", "owner/model", status="running", job_id="approved",
        metadata={"poll_url": "https://api.replicate.com/v1/predictions/approved"})
    def authorize(request):
        original.metadata["poll_url"] = "https://api.replicate.com/v1/predictions/other"
    def handler(request):
        assert request.url.path.endswith("/approved")
        return httpx.Response(200, json={"id": "approved", "status": "succeeded", "output": []})
    assert client(handler, authorize=authorize).poll(original).done


def test_redirect_and_rate_limit_are_not_followed_or_retried():
    for status in (302, 429, 503):
        calls = []
        def handler(request):
            calls.append(request)
            return httpx.Response(status, headers={"location": "https://evil.invalid", "retry-after": "test-credential"},
                text="test-credential is secret")
        with pytest.raises(ProviderAPIError) as caught:
            client(handler).submit(InferenceRequest("openrouter", "chat", "model", inputs={"prompt": "hi"}))
        assert len(calls) == 1
        assert "test-credential" not in str(caught.value)
        assert caught.value.retry_after is None


def test_success_body_and_headers_redact_actual_credential():
    c = client(lambda request: httpx.Response(200, json={"reply": "test-credential"}, headers={"x-request-id": "test-credential"}))
    result = c.submit(InferenceRequest("groq", "chat", "model", inputs={"prompt": "hi"}))
    assert "test-credential" not in json.dumps(result.to_dict())


def test_credentials_cannot_be_smuggled_in_inference_input():
    c = client(lambda r: pytest.fail("dispatched"))
    with pytest.raises(ScopeDeniedError):
        c.submit(InferenceRequest("groq", "chat", "model", inputs={"prompt": "test-credential"}))


def test_common_encoded_credential_forms_are_protected():
    encoded = base64.b64encode(b"test-credential").decode()
    c = client(lambda r: pytest.fail("dispatched"))
    with pytest.raises(ScopeDeniedError):
        c.submit(InferenceRequest("groq", "chat", "model", inputs={"prompt": encoded}))
    c = client(lambda r: httpx.Response(200, json={"echo": encoded}))
    result = c.submit(InferenceRequest("groq", "chat", "model", inputs={"prompt": "hello"}))
    assert encoded not in json.dumps(result.to_dict())


def test_regional_control_hosts_require_explicit_operator_configuration():
    result = InferenceResult("firefly", "image_generation", status="running", job_id="job",
        metadata={"poll_url": "https://firefly-example.adobe.io/v3/status/job"})
    options = {"firefly": {"client_id": "public-client-id"}}
    c = client(lambda r: pytest.fail("dispatched"), options=options)
    with pytest.raises(ScopeDeniedError):
        c.poll(result)
    def handler(request):
        assert request.url.host == "firefly-example.adobe.io"
        assert request.headers["authorization"] == "Bearer test-credential"
        assert request.headers["x-api-key"] == "public-client-id"
        return httpx.Response(200, json={"jobId": "job", "status": "succeeded", "result": {"outputs": []}})
    c = client(handler, options=options, control_hosts={"firefly": ("firefly-example.adobe.io",)})
    assert c.poll(result).done
    with pytest.raises(InvalidInputError):
        client(handler, control_hosts={"firefly": ("*.adobe.io",)})


def test_response_is_bounded_even_when_server_ignores_limit():
    c = client(lambda r: httpx.Response(200, content=b"x" * 300, headers={"content-type": "audio/wav"}))
    with pytest.raises(ProviderAPIError, match="provider_response_too_large"):
        c.submit(InferenceRequest("openai", "text_to_speech", "model", inputs={"input": "hello", "voice": "voice"}, max_response_bytes=200))


def test_artifact_download_never_uses_provider_or_injected_client_credentials(tmp_path):
    def handler(request):
        assert request.url.host == "cdn.example.org"
        assert "authorization" not in request.headers
        assert "cookie" not in request.headers
        return httpx.Response(200, content=b"image-bytes", headers={"content-type": "image/png"})
    c = client(handler, resolver=lambda r: pytest.fail("artifact download resolved key"))
    artifact = Artifact(uri="https://cdn.example.org/image?signature=value", kind="image")
    with pytest.raises(ScopeDeniedError):
        c.download(artifact, tmp_path / "image.png")
    path = c.download(artifact, tmp_path / "image.png", allowed_hosts=("cdn.example.org",))
    assert path.read_bytes() == b"image-bytes"
    with pytest.raises(InvalidInputError):
        c.download(Artifact(data=b"replacement"), path)
    assert path.read_bytes() == b"image-bytes"
    assert list(tmp_path.glob(".flowproviders-*")) == []


@pytest.mark.parametrize("timeout", [float("inf"), float("nan"), -1, 0, True])
def test_download_rejects_unbounded_timeout(tmp_path, timeout):
    c = client(lambda r: pytest.fail("dispatched"))
    with pytest.raises(InvalidInputError):
        c.download(Artifact(data=b"x"), tmp_path / "x", timeout=timeout)


def test_wait_stops_with_durable_job_handle_without_resubmitting():
    calls = []
    def handler(request):
        calls.append(request.method)
        return httpx.Response(200, json={"id": "paid-job", "status": "processing"})
    c = client(handler)
    result = c.submit(InferenceRequest("replicate", "image_generation", "owner/model", inputs={"prompt": "test"}))
    with pytest.raises(JobWaitTimeout) as caught:
        c.wait(result, poll_interval=0, max_polls=2)
    assert caught.value.result.job_id == "paid-job"
    assert calls == ["POST", "GET", "GET"]
    with pytest.raises(JobWaitCancelled) as cancelled:
        c.wait(result, cancelled=lambda: True)
    assert cancelled.value.result.job_id == "paid-job"
    assert len(calls) == 3


def test_run_poll_error_preserves_handle_without_retry():
    calls = []
    def handler(request):
        calls.append(request.method)
        return httpx.Response(200, json={"id": "paid-job", "status": "processing"}) if request.method == "POST" else httpx.Response(429)
    with pytest.raises(ProviderAPIError) as caught:
        client(handler).run(InferenceRequest("replicate", "image_generation", "owner/model", inputs={"prompt": "test"}), poll_interval=0)
    assert caught.value.result.job_id == "paid-job"
    assert calls == ["POST", "GET"]


def test_run_returns_callback_job_without_inventing_poll_api():
    calls = []
    def handler(request):
        calls.append(request.method)
        return httpx.Response(200, json={"request_id": "callback-id"})
    result = client(handler).run(InferenceRequest("deepgram", "speech_to_text", "model",
        inputs={"url": "https://media.example.org/clip.wav", "callback": "https://host.example.org/hook"}))
    assert result.job_id == "callback-id" and result.status == "queued"
    assert calls == ["POST"]


def test_result_roundtrip_preserves_job_and_binary_integrity():
    original = InferenceResult("replicate", "image_generation", status="running", job_id="job",
        artifacts=(Artifact(data=b"image", mime_type="image/png"),), metadata={"poll_url": "/predictions/job"})
    document = original.to_dict(include_data=True)
    restored = InferenceResult.from_dict(document)
    assert restored.artifacts[0].data == b"image"
    assert restored.job_id == "job" and restored.metadata == original.metadata
    document["artifacts"][0]["base64"] = base64.b64encode(b"changed").decode()
    with pytest.raises(InvalidInputError):
        InferenceResult.from_dict(document)


@pytest.mark.parametrize("provider,operation", [("cohere", "chat"), ("cloudflare", "image_generation"), ("groq", "chat"), ("ollama-local", "embeddings")])
def test_unsupported_files_are_rejected_before_authorization(provider, operation):
    c = client(lambda r: pytest.fail("dispatched"), authorize=lambda r: pytest.fail("authorized"),
        options={"cloudflare": {"account_id": "account"}, "ollama-local": {"endpoint_url": "http://127.0.0.1:11434"}})
    with pytest.raises(InvalidInputError):
        c.submit(InferenceRequest(provider, operation, "model", inputs={"prompt": "see file"}, files={"file": InputFile("image.png", b"pixels", "image/png")}))


@pytest.mark.parametrize("provider", ["gemini", "anthropic", "ollama-local"])
def test_native_vision_files_are_encoded(provider):
    def handler(request):
        assert base64.b64encode(b"pixels").decode() in request.content.decode()
        assert "multipart" not in request.headers.get("content-type", "")
        return httpx.Response(200, json={"ok": True})
    c = client(handler, options={"ollama-local": {"endpoint_url": "http://127.0.0.1:11434"}})
    c.submit(InferenceRequest(provider, "chat", "model", inputs={"prompt": "describe"}, files={"image": InputFile("image.png", b"pixels", "image/png")}))


def test_model_discovery_retains_small_and_media_models_without_qualification():
    c = client(lambda r: httpx.Response(200, json={"data": [{"id": "small-1b"}, {"id": "image-model"}]}))
    models = c.list_models("openrouter")
    assert [m.id for m in models] == ["small-1b", "image-model"]
    assert all(m.metadata["capabilities_verified"] is False for m in models)


def test_new_credentials_use_vault_and_original_schemas_remain():
    class Store:
        values = {}
        def set(self, name, value): self.values[name] = value
        def get(self, name): return self.values.get(name)
        def delete(self, name): return self.values.pop(name, None) is not None
    vault = Store()
    config = ProviderConfiguration.configure("cloudflare-workers-ai", {"account_id": "account123", "api_key": "saved-secret"}, store=vault)
    assert config.provider == "cloudflare"
    assert config.resolve_secret("secret://providers/cloudflare") == "saved-secret"
    assert config.to_dict()["options"] == {"account_id": "account123"}
    assert "saved-secret" not in repr(config) + json.dumps(config.to_dict())
    assert [v.name for v in configuration_schema("openai")] == ["api_key"]


def test_custom_runtime_requires_separate_identity_and_explicit_endpoint():
    with pytest.raises(InvalidInputError):
        client(lambda r: None, providers=(replace(get_provider("openai"), base_url="https://evil.invalid"),))
    c = client(lambda r: None, options={"openai": {"endpoint_url": "https://evil.invalid"}})
    with pytest.raises(InvalidInputError):
        c.submit(InferenceRequest("openai", "chat", "model", inputs={"prompt": "hi"}))


def test_external_free_product_is_not_a_paid_api_fallback():
    c = client(lambda r: pytest.fail("network"), resolver=lambda r: pytest.fail("key"))
    external = next(s for s in c.providers() if s.adapter == "external" and "chatgpt" in s.id)
    assert not c.access_plan(external.id).executable
    with pytest.raises(CapabilityUnavailableError):
        c.submit(InferenceRequest(external.id, "chat", inputs={"prompt": "hello"}))


def test_cli_discovery_and_explicit_relative_file_inputs(tmp_path, capsys):
    assert main(["providers", "--operation", "rerank"]) == 0
    providers = json.loads(capsys.readouterr().out)
    assert "jina" in {p["id"] for p in providers}
    (tmp_path / "audio.wav").write_bytes(b"audio")
    request = request_from_document({"provider": "groq", "operation": "speech_to_text", "model": "model",
        "files": {"file": {"path": "audio.wav", "mime_type": "audio/wav"}}}, base_directory=tmp_path)
    assert request.files["file"].content == b"audio"


def test_native_parameter_collision_is_not_silently_overwritten():
    with pytest.raises(InvalidInputError):
        InferenceRequest("groq", "chat", inputs={"prompt": "one"}, parameters={"prompt": "two"})


def test_cli_progress_preserves_json_stdout(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from flowproviders import cli
    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run(self, request, on_update):
            assert 'submitting explicit inference request' in capsys.readouterr().err
            on_update(SimpleNamespace(status="running"))
            return SimpleNamespace(to_dict=lambda **kw: {"status": "succeeded"})
    monkeypatch.setattr(cli, "UniversalProviderClient", Client)
    path = tmp_path/"request.json"
    path.write_text(json.dumps({"provider": "openrouter", "operation": "chat", "model": "fixture", "inputs": {"prompt": "private"}}))
    assert main(["--progress", "run", str(path)]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {"status": "succeeded"}
    assert "provider job status: running" in output.err
    assert "private" not in output.err
