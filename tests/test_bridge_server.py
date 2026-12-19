"""In-memory WSGI bridge contract, authorization, bounds and codec roundtrips."""

import base64
import hashlib
import io
import json
from urllib.parse import unquote

import pytest

from flowproviders.bridge_adapters import decode_bridge, decode_bridge_poll, prepare_bridge, prepare_bridge_poll
from flowproviders.bridge_server import BridgeApplication
from flowproviders.errors import DomainError, InvalidInputError
from flowproviders.universal_types import Artifact, InferenceRequest, InferenceResult, InputFile, ProviderSpec


SPEC = ProviderSpec("custom-app", "Local bridge", "bridge", "http://127.0.0.1:8000", ("text_generation", "image_generation"))


def inference(**kwargs):
    values = {"provider": SPEC.id, "operation": "text_generation", "inputs": {"prompt": "Hello"}}
    values.update(kwargs)
    return InferenceRequest(**values)


def payload(request=None):
    prepared = prepare_bridge(request or inference(), SPEC, {})
    return prepared.json


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


class TrackedInput(io.BytesIO):
    def __init__(self, content=b"", *, forbidden=False, short_read=None):
        super().__init__(content)
        self.reads = []
        self.forbidden = forbidden
        self.short_read = short_read

    def read(self, size=-1):
        assert not self.forbidden, "Request body must not be read on this path"
        assert isinstance(size, int) and size >= 0, "Unbounded input read"
        self.reads.append(size)
        return super().read(min(size, self.short_read) if self.short_read else size)


def wsgi(app, method="POST", path="/inference", body=None, *, headers=None,
         remote="127.0.0.1", stream=None, environ_extra=None):
    raw = encoded(payload()) if body is None and method == "POST" else body or b""
    environ = {
        "REQUEST_METHOD": method, "PATH_INFO": path, "SCRIPT_NAME": "", "QUERY_STRING": "",
        "SERVER_NAME": "localhost", "SERVER_PORT": "8000", "SERVER_PROTOCOL": "HTTP/1.1",
        "REMOTE_ADDR": remote, "wsgi.version": (1, 0), "wsgi.url_scheme": "http",
        "wsgi.input": stream if stream is not None else io.BytesIO(raw),
        "wsgi.errors": io.StringIO(), "wsgi.multithread": False,
        "wsgi.multiprocess": False, "wsgi.run_once": False,
    }
    if method == "POST":
        environ.update({"CONTENT_TYPE": "application/json", "CONTENT_LENGTH": str(len(raw))})
    for key, value in (headers or {}).items():
        env_key = key.upper().replace("-", "_")
        if env_key not in {"CONTENT_TYPE", "CONTENT_LENGTH"}:
            env_key = "HTTP_" + env_key
        if value is None:
            environ.pop(env_key, None)
        else:
            environ[env_key] = value
    environ.update(environ_extra or {})
    captured = {}

    def start_response(status, response_headers, exc_info=None):
        assert not captured, "start_response called more than once"
        captured.update(status=int(status.split(" ", 1)[0]), headers={k.lower(): v for k, v in response_headers})

    iterable = app(environ, start_response)
    try:
        response_body = b"".join(iterable)
    finally:
        close = getattr(iterable, "close", None)
        if close:
            close()
    assert captured
    if "content-length" in captured["headers"]:
        assert int(captured["headers"]["content-length"]) == len(response_body)
    return captured["status"], captured["headers"], response_body


def success(request):
    return InferenceResult(request.provider, request.operation, request.model, output={"text": "Hello"})


def test_real_codec_to_wsgi_to_codec_roundtrip_decodes_files_and_outputs():
    original = inference(operation="image_generation", model="chosen", inputs={"prompt": "Sketch 雪"},
                         parameters={"seed": 7}, files={"image": InputFile("source.png", b"source-image", "image/png")})
    calls = []

    def submit(request):
        calls.append(request)
        assert isinstance(request, InferenceRequest)
        assert request.to_dict() == original.to_dict()
        assert request.files["image"].content == b"source-image"
        return InferenceResult(request.provider, request.operation, request.model,
                               output={"native": {"seed": 7}},
                               artifacts=(Artifact(data=b"generated", mime_type="image/png", kind="image"),),
                               usage={"credits": 1})

    prepared = prepare_bridge(original, SPEC, {})
    status, headers, body = wsgi(BridgeApplication(submit), prepared.method, prepared.path, encoded(prepared.json))
    assert status == 200 and headers["content-type"].startswith("application/json")
    wire = json.loads(body)
    assert wire["artifacts"][0]["base64"] == base64.b64encode(b"generated").decode()
    result = decode_bridge(original, SPEC, wire)
    assert result.status == "succeeded" and result.artifacts[0].data == b"generated"
    assert result.output == {"native": {"seed": 7}} and result.usage == {"credits": 1}
    assert len(calls) == 1


@pytest.mark.parametrize("address", ["127.0.0.1", "127.0.0.2", "::1"])
def test_tokenless_service_accepts_only_actual_loopback_peer(address):
    assert wsgi(BridgeApplication(success), remote=address)[0] == 200


@pytest.mark.parametrize("address", ["198.51.100.5", "::", "localhost", "", None])
def test_tokenless_remote_denial_ignores_forwarding_or_host_headers(address):
    calls = []
    app = BridgeApplication(lambda request: calls.append(request) or success(request))
    stream = TrackedInput(forbidden=True)
    status, _, _ = wsgi(app, remote=address, stream=stream,
                        headers={"Host": "localhost", "X-Forwarded-For": "127.0.0.1"})
    assert status == 403 and calls == [] and stream.reads == []


@pytest.mark.parametrize("authorization", [None, "", "Basic secret-token", "Bearer wrong", "Bearer secret-token-more"])
def test_bearer_authentication_fails_before_body_read(authorization):
    calls = []
    stream = TrackedInput(forbidden=True)
    app = BridgeApplication(lambda request: calls.append(request) or success(request), token="secret-token")
    status, headers, body = wsgi(app, remote="198.51.100.8", stream=stream, headers={"Authorization": authorization})
    assert status == 401 and headers["www-authenticate"].lower().startswith("bearer")
    assert b"secret-token" not in body and calls == [] and stream.reads == []


@pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER"])
def test_valid_exact_token_allows_remote_peer(scheme):
    app = BridgeApplication(success, token="secret-token")
    assert wsgi(app, remote="198.51.100.8", headers={"Authorization": scheme + " secret-token"})[0] == 200


def test_read_is_bounded_to_declared_length_and_ignores_trailing_bytes():
    raw = encoded(payload())
    stream = TrackedInput(raw + b"TRAILING_BYTES_MUST_NOT_BE_READ")
    assert wsgi(BridgeApplication(success), body=raw, stream=stream)[0] == 200
    assert stream.tell() == len(raw)
    assert stream.reads and all(0 <= size <= len(raw) for size in stream.reads)


def test_short_reads_are_accumulated_but_premature_eof_is_bad_request():
    raw = encoded(payload())
    stream = TrackedInput(raw, short_read=7)
    assert wsgi(BridgeApplication(success), body=raw, stream=stream)[0] == 200
    assert stream.tell() == len(raw) and len(stream.reads) > 1
    calls = []
    app = BridgeApplication(lambda request: calls.append(request) or success(request))
    assert wsgi(app, body=raw, stream=TrackedInput(raw[:-5]))[0] == 400
    assert calls == []


@pytest.mark.parametrize(("length", "expected"), [(None, 411), ("abc", 400), ("-1", 400), ("+5", 400), ("1.5", 400), ("١", 400)])
def test_content_length_is_required_and_strict(length, expected):
    stream = TrackedInput(forbidden=True)
    status, _, _ = wsgi(BridgeApplication(success), stream=stream, headers={"Content-Length": length})
    assert status == expected and stream.reads == []


def test_body_limit_rejects_declared_oversize_before_read():
    stream = TrackedInput(forbidden=True)
    assert wsgi(BridgeApplication(success, max_body_bytes=32), stream=stream)[0] == 413
    assert stream.reads == []


@pytest.mark.parametrize("mime", ["text/plain", "application/octet-stream", "application/json; charset=latin-1"])
def test_only_json_utf8_is_accepted(mime):
    assert wsgi(BridgeApplication(success), headers={"Content-Type": mime})[0] == 415


def test_json_utf8_parameter_is_accepted():
    assert wsgi(BridgeApplication(success), headers={"Content-Type": "application/json; charset=UTF-8"})[0] == 200


@pytest.mark.parametrize(("method", "path", "allowed"), [
    ("GET", "/inference", "POST"), ("PUT", "/inference", "POST"),
    ("POST", "/jobs/one", "GET"), ("PUT", "/jobs/one", "DELETE"),
])
def test_known_routes_reject_wrong_methods_with_allow(method, path, allowed):
    status, headers, _ = wsgi(BridgeApplication(success), method, path)
    assert status == 405 and allowed in headers["allow"]


def test_head_wrong_method_has_no_body_and_unknown_path_is_not_found():
    status, headers, body = wsgi(BridgeApplication(success), "HEAD", "/inference")
    assert status == 405 and body == b"" and headers["content-length"] == "0"
    assert "POST" in headers["allow"]
    assert wsgi(BridgeApplication(success), "GET", "/not-a-route")[0] == 404


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_absent_job_handlers_are_explicitly_unavailable(method):
    assert wsgi(BridgeApplication(success), method, "/jobs/one")[0] == 501


@pytest.mark.parametrize("identifier", ["job-one", "job/part", "%2F", "job:one", "job-雪"])
def test_async_poll_roundtrip_uses_opaque_decoded_wsgi_id_without_double_decode(identifier):
    request = inference()
    submissions, polls, cancellations = [], [], []

    def submit(value):
        submissions.append(value)
        return InferenceResult(value.provider, value.operation, status="queued", job_id=identifier)

    def poll(job_id):
        polls.append(job_id)
        return InferenceResult(request.provider, request.operation, status="succeeded", job_id=job_id, output={"text": "done"})

    def cancel(job_id):
        cancellations.append(job_id)
        return InferenceResult(request.provider, request.operation, status="cancelled", job_id=job_id)

    app = BridgeApplication(submit, poll=poll, cancel=cancel)
    status, _, body = wsgi(app, body=encoded(payload(request)))
    assert status == 200
    initial = decode_bridge(request, SPEC, json.loads(body))
    prepared = prepare_bridge_poll(initial, SPEC, {})
    # A WSGI server has already URL-decoded PATH_INFO once.
    path_info = unquote(prepared.path).encode("utf-8").decode("latin-1")
    status, _, body = wsgi(app, prepared.method, path_info)
    assert status == 200 and polls == [identifier]
    result = decode_bridge_poll(initial, SPEC, json.loads(body))
    assert result.status == "succeeded" and result.job_id == identifier
    status, _, body = wsgi(app, "DELETE", path_info)
    assert status == 200 and json.loads(body)["status"] == "cancelled"
    assert cancellations == [identifier] and len(submissions) == 1


@pytest.mark.parametrize("body", [
    b"not-json", b"[]", b"null", b"\xff", b'{"provider":"custom-app","provider":"other","operation":"text_generation"}',
    b'{"provider":"custom-app","operation":"text_generation","inputs":{"value":NaN}}',
    b'{"provider":"custom-app","operation":"text_generation","inputs":{"value":1e999}}',
])
def test_json_must_be_finite_object_without_duplicate_keys(body):
    calls = []
    app = BridgeApplication(lambda request: calls.append(request) or success(request))
    assert wsgi(app, body=body)[0] == 400 and calls == []


@pytest.mark.parametrize("change", [
    {"provider": "../bad"}, {"operation": None}, {"unknown_field": True},
    {"inputs": []}, {"parameters": []}, {"files": []}, {"timeout_seconds": "120"},
    {"max_response_bytes": True}, {"inputs": {"same": 1}, "parameters": {"same": 2}},
])
def test_input_schema_rejects_invalid_fields_before_callback(change):
    calls = []
    app = BridgeApplication(lambda request: calls.append(request) or success(request))
    assert wsgi(app, body=encoded({**payload(), **change}))[0] == 400 and calls == []


@pytest.mark.parametrize("field", ["filename", "mime_type", "size_bytes", "sha256", "base64"])
def test_all_file_descriptor_fields_are_required(field):
    value = payload(inference(files={"file": InputFile("file.bin", b"abc")}))
    value["files"]["file"].pop(field)
    calls = []
    assert wsgi(BridgeApplication(lambda request: calls.append(request) or success(request)), body=encoded(value))[0] == 400
    assert calls == []


@pytest.mark.parametrize("change", [
    {"base64": "!invalid!"}, {"base64": "YWJj\n"}, {"base64": 123},
    {"size_bytes": 4}, {"size_bytes": True}, {"sha256": "0" * 64},
    {"filename": "../bad.bin"}, {"mime_type": "not a media type"}, {"extra": "unknown"},
])
def test_file_integrity_and_schema_are_checked_before_callback(change):
    value = payload(inference(files={"file": InputFile("file.bin", b"abc")}))
    value["files"]["file"].update(change)
    calls = []
    assert wsgi(BridgeApplication(lambda request: calls.append(request) or success(request)), body=encoded(value))[0] == 400
    assert calls == []


def test_empty_file_bytes_are_valid_when_metadata_matches():
    captured = []
    value = payload(inference(files={"file": InputFile(None, b"", "application/octet-stream")}))
    assert value["files"]["file"]["sha256"] == hashlib.sha256(b"").hexdigest()
    assert wsgi(BridgeApplication(lambda request: captured.append(request) or success(request)), body=encoded(value))[0] == 200
    assert captured[0].files["file"].content == b"" and captured[0].files["file"].filename is None


@pytest.mark.parametrize("callback_result", [
    {"status": "succeeded"}, None,
    InferenceResult(SPEC.id, "text_generation", status="queued"),
    InferenceResult(SPEC.id, "text_generation", output={"bad": float("nan")}),
    InferenceResult("different-provider", "text_generation"),
    InferenceResult(SPEC.id, "different-operation"),
])
def test_invalid_callback_results_return_sanitized_server_error(callback_result):
    status, _, body = wsgi(BridgeApplication(lambda _: callback_result))
    assert status == 500 and b"internal_error" in body


def test_callback_exceptions_never_leak_message_or_request_data():
    marker = "private-credential-and-input-marker"
    for exception in (InvalidInputError(marker), RuntimeError(marker)):
        def submit(_, error=exception):
            raise error
        status, _, body = wsgi(BridgeApplication(submit))
        assert 400 <= status <= 599 and marker.encode() not in body
        assert b"Traceback" not in body
    assert wsgi(BridgeApplication(lambda _: (_ for _ in ()).throw(RuntimeError(marker))))[0] == 500


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_unknown_job_and_mismatched_job_result_are_safely_classified(method):
    def unknown(_):
        raise KeyError("private-job-information")
    app = BridgeApplication(success, poll=unknown, cancel=unknown)
    status, _, body = wsgi(app, method, "/jobs/missing")
    assert status == 404 and b"private-job-information" not in body
    wrong = lambda _: InferenceResult(SPEC.id, "text_generation", job_id="different")
    status, _, body = wsgi(BridgeApplication(success, poll=wrong, cancel=wrong), method, "/jobs/expected")
    assert status == 500 and b"internal_error" in body


def test_output_limit_is_enforced_even_when_error_payload_cannot_fit():
    oversized = lambda request: InferenceResult(request.provider, request.operation, output="x" * 1000)
    status, _, body = wsgi(BridgeApplication(oversized, max_output_bytes=128))
    assert status == 500 and len(body) <= 128 and b"internal_error" in body
    status, _, body = wsgi(BridgeApplication(oversized, max_output_bytes=1))
    assert status == 500 and body == b""


@pytest.mark.parametrize("limit", [True, False, 0, -1, 1.5, "1024", 512 * 1024 * 1024 + 1])
@pytest.mark.parametrize("option", ["max_body_bytes", "max_output_bytes"])
def test_configuration_limits_must_be_bounded_integers(option, limit):
    with pytest.raises((DomainError, ValueError, TypeError)):
        BridgeApplication(success, **{option: limit})


@pytest.mark.parametrize("limit", [1, 512 * 1024 * 1024])
def test_configuration_accepts_boundary_limits_without_allocating_them(limit):
    assert callable(BridgeApplication(success, max_body_bytes=limit, max_output_bytes=limit))
