"""Mock-HTTP integration tests for catalogue, codecs, transport and jobs together."""

from __future__ import annotations

import base64
import json
from email import policy
from email.parser import BytesParser

import httpx
import pytest

from flowproviders import InferenceRequest, InputFile, UniversalProviderClient
from flowproviders.errors import CapabilityUnavailableError, ScopeDeniedError
from flowproviders.universal import JobWaitTimeout


@pytest.fixture
def make_client():
    transports = []

    def create(handler, *, options=None, authorize=None, resolver=None):
        http = httpx.Client(transport=httpx.MockTransport(handler))
        transports.append(http)
        return UniversalProviderClient(
            resolver or (lambda reference: "test-key-for-" + reference.rsplit("/", 1)[-1]),
            authorize=authorize or (lambda request: True), options=options, client=http,
        )

    yield create
    for http in transports:
        http.close()


def _json(request):
    return json.loads(request.content)


def _multipart(request):
    message = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + request.headers["content-type"].encode()
        + b"\r\nMIME-Version: 1.0\r\n\r\n" + request.content
    )
    return {
        part.get_param("name", header="content-disposition"):
            (part.get_filename(), part.get_payload(decode=True))
        for part in message.iter_parts()
    }


@pytest.mark.parametrize("provider,operation,model,inputs,options,url,header,prefix,body", [
    ("groq", "chat", "chosen-chat", {"prompt": "Hello"}, None,
     "https://api.groq.com/openai/v1/chat/completions", "authorization", "Bearer ",
     {"model": "chosen-chat", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 2048, "stream": False}),
    ("anthropic", "chat", "chosen-chat", {"prompt": "Hello", "system": "Be brief"}, None,
     "https://api.anthropic.com/v1/messages", "x-api-key", "",
     {"model": "chosen-chat", "messages": [{"role": "user", "content": "Hello"}], "system": "Be brief", "max_tokens": 2048, "stream": False}),
    ("gemini", "embeddings", "chosen-embed", {"input": "query"}, None,
     "https://generativelanguage.googleapis.com/v1beta/models/chosen-embed:embedContent", "x-goog-api-key", "",
     {"content": {"parts": [{"text": "query"}]}}),
    ("cohere", "embeddings", "chosen-embed", {"input": "query", "input_type": "search_query"}, None,
     "https://api.cohere.com/v2/embed", "authorization", "Bearer ",
     {"model": "chosen-embed", "texts": ["query"], "input_type": "search_query", "embedding_types": ["float"]}),
    ("jina", "rerank", "chosen-reranker", {"query": "q", "documents": ["a", "b"]}, None,
     "https://api.jina.ai/v1/rerank", "authorization", "Bearer ",
     {"model": "chosen-reranker", "query": "q", "documents": ["a", "b"]}),
    ("cloudflare", "chat", "@cf/chosen-model", {"messages": [{"role": "user", "content": "Hello"}]},
     {"cloudflare": {"account_id": "account123"}},
     "https://api.cloudflare.com/client/v4/accounts/account123/ai/run", "authorization", "Bearer ",
     {"model": "@cf/chosen-model", "input": {"messages": [{"role": "user", "content": "Hello"}]}}),
    ("pollinations", "chat", "chosen-chat", {"prompt": "Hello"}, None,
     "https://gen.pollinations.ai/v1/chat/completions", "authorization", "Bearer ",
     {"model": "chosen-chat", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 2048, "stream": False}),
    ("perplexity", "chat", "provider/chosen-model", {"prompt": "Hello"}, None,
     "https://api.perplexity.ai/orchestrator/v1/chat/completions", "authorization", "Bearer ",
     {"model": "provider/chosen-model", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 2048, "stream": False}),
    ("siliconflow-cn", "embeddings", "chosen-embed", {"input": ["q"]}, None,
     "https://api.siliconflow.cn/v1/embeddings", "authorization", "Bearer ",
     {"model": "chosen-embed", "input": ["q"]}),
    ("siliconflow", "embeddings", "chosen-embed", {"input": ["q"]}, None,
     "https://api.siliconflow.com/v1/embeddings", "authorization", "Bearer ",
     {"model": "chosen-embed", "input": ["q"]}),
])
def test_native_provider_destinations_and_payloads(make_client, provider, operation, model, inputs,
                                                  options, url, header, prefix, body):
    actions = []

    def authorize(request):
        actions.append(("authorize", request.provider, request.operation))
        return True

    def resolve(reference):
        actions.append(("credential", reference))
        return "test-key-for-" + provider

    def respond(request):
        actions.append(("http", str(request.url)))
        assert str(request.url) == url
        assert request.method == "POST"
        assert request.headers[header] == prefix + "test-key-for-" + provider
        assert _json(request) == body
        if provider == "anthropic":
            assert request.headers["anthropic-version"] == "2023-06-01"
        return httpx.Response(200, json={"id": "request-1", "usage": {"units": 1}, "result": "ok"})

    client = make_client(respond, options=options, authorize=authorize, resolver=resolve)
    result = client.submit(InferenceRequest(provider, operation, model, inputs=inputs))
    assert result.done and result.provider == provider and result.operation == operation
    assert [step[0] for step in actions] == ["authorize", "credential", "http"]
    assert result.metadata["http_status"] == 200


def test_fal_queue_completion_fetches_output_before_reporting_success(make_client):
    seen = []
    root = "https://queue.fal.run/fal-ai/chosen-image-model/requests/task-1"

    def respond(request):
        seen.append((request.method, str(request.url)))
        assert request.headers["authorization"] == "Key test-key-for-fal"
        if request.method == "POST":
            assert str(request.url) == "https://queue.fal.run/fal-ai/chosen-image-model"
            assert _json(request) == {"prompt": "A tree"}
            return httpx.Response(200, json={"request_id": "task-1", "status": "IN_QUEUE",
                "status_url": root + "/status", "response_url": root, "cancel_url": root + "/cancel"})
        if str(request.url).endswith("/status"):
            return httpx.Response(200, json={"request_id": "task-1", "status": "COMPLETED"})
        assert str(request.url) == root
        return httpx.Response(200, json={"images": [{"url": "https://cdn.example.test/tree.png"}], "seed": 123})

    client = make_client(respond)
    queued = client.submit(InferenceRequest("fal", "image_generation", "fal-ai/chosen-image-model", inputs={"prompt": "A tree"}))
    pending_output = client.poll(queued)
    assert not pending_output.done and pending_output.metadata["result_pending"]
    complete = client.poll(pending_output)
    assert complete.status == "succeeded"
    assert complete.artifacts[0].uri == "https://cdn.example.test/tree.png"
    assert [method for method, _ in seen] == ["POST", "GET", "GET"]


def test_replicate_wait_timeout_retains_resumable_handle_without_resubmission(make_client):
    seen = []
    polls = 0

    def respond(request):
        nonlocal polls
        seen.append((request.method, str(request.url)))
        assert request.headers["authorization"] == "Bearer test-key-for-replicate"
        if request.method == "POST":
            assert request.url.path == "/v1/models/owner/chosen-model/predictions"
            assert _json(request) == {"input": {"prompt": "A tree"}}
            return httpx.Response(201, json={"id": "prediction-1", "status": "starting"})
        polls += 1
        assert request.url.path == "/v1/predictions/prediction-1"
        return httpx.Response(200, json={"id": "prediction-1",
            "status": "processing" if polls == 1 else "succeeded",
            "output": None if polls == 1 else ["https://cdn.example.test/out.png"]})

    client = make_client(respond)
    with pytest.raises(JobWaitTimeout) as caught:
        client.run(InferenceRequest("replicate", "image_generation", "owner/chosen-model", inputs={"prompt": "A tree"}),
                   max_polls=1, poll_interval=0)
    saved = caught.value.result
    assert saved.job_id == "prediction-1" and saved.status == "running"
    resumed = client.poll(saved)
    assert resumed.status == "succeeded"
    assert resumed.artifacts[0].uri == "https://cdn.example.test/out.png"
    assert sum(method == "POST" for method, _ in seen) == 1
    assert len(seen) == 3


@pytest.mark.parametrize("provider,model,inputs,submission_path,creation,finished", [
    ("meshy", "chosen-geometry", {"prompt": "A chair", "should_texture": False},
     "/openapi/v2/text-to-3d", {"id": "task-1", "status": "PENDING"},
     {"id": "task-1", "status": "SUCCEEDED", "output": {"model_urls": {"glb": "https://cdn.example.test/model.glb"}}, "consumed_credits": 10}),
    ("tripo", "chosen-geometry", {"prompt": "A chair"},
     "/v3/generation/text-to-model", {"code": 0, "data": {"task_id": "task-1"}},
     {"code": 0, "data": {"task_id": "task-1", "status": "success", "output": {"model_url": "https://cdn.example.test/model.glb"}}}),
])
def test_3d_native_versions_submit_and_poll(make_client, provider, model, inputs, submission_path, creation, finished):
    seen = []

    def respond(request):
        seen.append(request.url.path)
        assert request.headers["authorization"] == "Bearer test-key-for-" + provider
        if request.method == "POST":
            assert request.url.path == submission_path
            payload = _json(request)
            assert payload["ai_model" if provider == "meshy" else "model"] == model
            return httpx.Response(200, json=creation)
        assert request.url.path == ("/openapi/v2/tasks/task-1" if provider == "meshy" else "/v3/tasks/task-1")
        return httpx.Response(200, json=finished)

    result = make_client(respond).run(InferenceRequest(provider, "model_3d", model, inputs=inputs), poll_interval=0)
    assert result.status == "succeeded"
    assert result.artifacts[0].uri == "https://cdn.example.test/model.glb"
    assert len(seen) == 2


def test_elevenlabs_multipart_transcription_and_binary_speech(make_client):
    seen = []

    def respond(request):
        seen.append(request.url.path)
        assert request.headers["xi-api-key"] == "test-key-for-elevenlabs"
        assert "authorization" not in request.headers
        if request.url.path == "/v1/speech-to-text":
            parts = _multipart(request)
            assert parts["file"] == ("sample.wav", b"RIFF-example-audio")
            assert parts["model_id"][1] == b"chosen-transcriber"
            assert parts["tag_audio_events"][1] == b"false"
            return httpx.Response(200, json={"text": "Hello", "language_code": "en"})
        assert request.url.path == "/v1/text-to-speech/voice-1"
        assert _json(request) == {"text": "Hello", "model_id": "chosen-tts"}
        return httpx.Response(200, content=b"ID3-example-mp3", headers={"Content-Type": "audio/mpeg"})

    client = make_client(respond)
    transcript = client.submit(InferenceRequest("elevenlabs", "speech_to_text", "chosen-transcriber",
        inputs={"tag_audio_events": False}, files={"file": InputFile("sample.wav", b"RIFF-example-audio", "audio/wav")}))
    assert transcript.output["text"] == "Hello"
    speech = client.submit(InferenceRequest("elevenlabs", "text_to_speech", "chosen-tts", inputs={"voice_id": "voice-1", "text": "Hello"}))
    assert speech.artifacts[0].data == b"ID3-example-mp3"
    assert speech.artifacts[0].mime_type == "audio/mpeg"
    assert len(seen) == 2


def test_deepgram_raw_audio_uses_token_header_and_query_parameters(make_client):
    def respond(request):
        assert str(request.url).startswith("https://api.deepgram.com/v1/listen?")
        assert request.headers["authorization"] == "Token test-key-for-deepgram"
        assert request.headers["content-type"] == "audio/wav"
        assert request.content == b"RIFF-example-audio"
        assert request.url.params["model"] == "chosen-stt"
        assert request.url.params["smart_format"] == "true"
        return httpx.Response(200, json={"results": {"channels": []}, "metadata": {"request_id": "speech-1"}})

    result = make_client(respond).submit(InferenceRequest("deepgram", "speech_to_text", "chosen-stt",
        inputs={"smart_format": True}, files={"audio": InputFile("sample.wav", b"RIFF-example-audio", "audio/wav")}))
    assert result.done


def test_assemblyai_upload_then_transcribe_and_poll_uses_separate_http_actions(make_client):
    seen = []

    def respond(request):
        seen.append((request.method, request.url.path))
        assert request.headers["authorization"] == "test-key-for-assemblyai"
        if request.url.path == "/v2/upload":
            assert request.content == b"RIFF-example-audio"
            return httpx.Response(200, json={"upload_url": "https://cdn.example.test/uploaded.wav"})
        if request.method == "POST":
            assert request.url.path == "/v2/transcript"
            assert _json(request) == {"audio_url": "https://cdn.example.test/uploaded.wav", "speech_models": ["chosen-stt"]}
            return httpx.Response(200, json={"id": "transcript-1", "status": "queued"})
        assert request.url.path == "/v2/transcript/transcript-1"
        return httpx.Response(200, json={"id": "transcript-1", "status": "completed", "text": "Hello"})

    client = make_client(respond)
    uploaded = client.submit(InferenceRequest("assemblyai", "audio_upload",
        files={"audio": InputFile("sample.wav", b"RIFF-example-audio", "audio/wav")}))
    result = client.run(InferenceRequest("assemblyai", "speech_to_text", "chosen-stt",
        inputs={"audio_url": uploaded.output["upload_url"]}), poll_interval=0)
    assert result.output["text"] == "Hello"
    assert seen == [("POST", "/v2/upload"), ("POST", "/v2/transcript"), ("GET", "/v2/transcript/transcript-1")]


def test_reka_upload_polls_upload_status_without_claiming_indexing(make_client):
    seen = []

    def respond(request):
        seen.append((request.method, request.url.path))
        assert request.headers["x-api-key"] == "test-key-for-reka"
        if request.method == "POST":
            assert request.url.path == "/v2/videos"
            assert _multipart(request)["file"] == ("clip.mp4", b"example-video")
            return httpx.Response(200, json={"video_id": "video-1", "status": "uploading"})
        assert request.url.path == "/v2/videos/video-1"
        return httpx.Response(200, json={"video_id": "video-1", "status": "uploaded"})

    result = make_client(respond).run(InferenceRequest("reka", "video_upload",
        files={"file": InputFile("clip.mp4", b"example-video", "video/mp4")}), poll_interval=0)
    assert result.status == "succeeded" and result.metadata["upload_only"]
    assert seen == [("POST", "/v2/videos"), ("GET", "/v2/videos/video-1")]


def test_mcp_initialize_notification_and_one_tool_call_use_official_endpoint(make_client):
    methods = []
    authorized = []

    def respond(request):
        assert str(request.url) == "https://mcp.recraft.ai/mcp"
        assert request.headers["authorization"] == "Bearer test-key-for-recraft-mcp"
        message = _json(request)
        methods.append(message["method"])
        if message["method"] == "initialize":
            assert "mcp-session-id" not in request.headers
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": {
                "protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "mock", "version": "1"}}},
                headers={"Mcp-Session-Id": "session-1"})
        assert request.headers["mcp-session-id"] == "session-1"
        assert request.headers["mcp-protocol-version"] == "2025-06-18"
        if message["method"] == "notifications/initialized":
            return httpx.Response(202)
        assert message["method"] == "tools/call"
        assert message["params"] == {"name": "generate_image", "arguments": {"prompt": "A tree"}}
        response = {"jsonrpc": "2.0", "id": message["id"], "result": {
            "content": [{"type": "image", "data": base64.b64encode(b"example-png").decode(), "mimeType": "image/png"}],
            "isError": False}}
        return httpx.Response(200, text="event: message\ndata: " + json.dumps(response) + "\n\n",
                              headers={"Content-Type": "text/event-stream"})

    def approve(request):
        authorized.append(request.to_dict())
        return True

    result = make_client(respond, authorize=approve).call_tool("recraft-mcp", "generate_image", {"prompt": "A tree"})
    assert methods == ["initialize", "notifications/initialized", "tools/call"]
    assert len(authorized) == 1
    assert result.status == "succeeded"
    assert result.artifacts[0].data == b"example-png"
    assert result.artifacts[0].mime_type == "image/png"


def test_gradio_explicit_space_endpoint_uses_bounded_sse_result(make_client):
    seen = []

    def respond(request):
        seen.append((request.method, request.url.path))
        assert request.url.host == "operator-approved-demo.hf.space"
        assert "authorization" not in request.headers
        if request.method == "POST":
            assert _json(request) == {"data": ["A tree", 123]}
            return httpx.Response(200, json={"event_id": "event-1"})
        assert request.headers["accept"] == "text/event-stream"
        output = [{"url": "https://cdn.example.test/tree.png", "mime_type": "image/png", "meta": {"_type": "gradio.FileData"}}]
        return httpx.Response(200, text="event: heartbeat\ndata: null\n\nevent: complete\ndata: " + json.dumps(output) + "\n\n",
                              headers={"Content-Type": "text/event-stream"})

    client = make_client(respond,
        options={"huggingface-spaces": {"endpoint_url": "https://operator-approved-demo.hf.space", "api_name": "predict"}},
        resolver=lambda reference: None)
    result = client.run(InferenceRequest("huggingface-spaces", "image_generation", inputs={"data": ["A tree", 123]}), poll_interval=0)
    assert result.status == "succeeded"
    assert result.artifacts[0].uri == "https://cdn.example.test/tree.png"
    assert seen == [("POST", "/gradio_api/call/predict"), ("GET", "/gradio_api/call/predict/event-1")]


@pytest.mark.parametrize("provider,operation,model", [
    ("chatgpt", "chat", ""),
    ("arena", "chat", ""),
    ("github-models", "chat", ""),
    ("mistral-api-free-unavailable", "chat", ""),
    ("cloudflare", "chat", "@cf/chosen-model"),
    ("huggingface-spaces", "image_generation", ""),
    ("modal", "tool_call", ""),
    ("jina", "chat", "chosen-model"),
])
def test_external_unsupported_and_unconfigured_routes_fail_before_credentials_or_http(make_client, provider, operation, model):
    def forbidden(*args):
        pytest.fail("Unusable route touched authorization, credentials or HTTP")

    client = make_client(forbidden, authorize=forbidden, resolver=forbidden)
    with pytest.raises(CapabilityUnavailableError):
        client.submit(InferenceRequest(provider, operation, model, inputs={"prompt": "Hello"}))


def test_provider_returned_poll_url_cannot_send_api_key_to_another_origin(make_client):
    seen = []

    def respond(request):
        seen.append(str(request.url))
        assert request.url.host == "api.replicate.com"
        return httpx.Response(201, json={"id": "prediction-1", "status": "starting",
            "urls": {"get": "https://unapproved.example.test/predictions/prediction-1"}})

    client = make_client(respond)
    queued = client.submit(InferenceRequest("replicate", "image_generation", "owner/chosen-model", inputs={"prompt": "A tree"}))
    with pytest.raises(ScopeDeniedError):
        client.poll(queued)
    assert len(seen) == 1
