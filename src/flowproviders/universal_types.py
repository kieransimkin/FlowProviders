"""Provider-independent inference, artifact and job contracts.

The original bounded text contracts remain unchanged. Native JSON fields are
preserved here because a universal interface must not silently discard features
that do not fit a chat-completions schema.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from .errors import InvalidInputError
from .serialization import content_hash

_ID = re.compile(r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*\Z")
TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})
JOB_STATES = TERMINAL_STATES | {"queued", "running", "unknown"}
MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_TRANSFER_BYTES = 512 * 1024 * 1024


def json_copy(value: Any, *, limit: int = MAX_BODY_BYTES) -> Any:
    """Reject non-JSON/non-finite values and detach callers' mutable dictionaries."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > limit:
            raise ValueError
        return json.loads(encoded)
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise InvalidInputError("Inference data must be bounded finite JSON.") from None


@dataclass(frozen=True, slots=True)
class InputFile:
    filename: str | None
    content: bytes = field(repr=False)
    mime_type: str = "application/octet-stream"

    def __post_init__(self) -> None:
        if not isinstance(self.content, bytes) or len(self.content) > MAX_TRANSFER_BYTES:
            raise InvalidInputError("Input files require bounded bytes.")
        if self.filename is not None and (
            not isinstance(self.filename, str) or not 1 <= len(self.filename) <= 255
            or any(c in self.filename for c in "\r\n\x00/\\")
        ):
            raise InvalidInputError("Input filename must be a plain bounded filename.")
        if not isinstance(self.mime_type, str) or not re.fullmatch(r"[\w.+-]+/[\w.+-]+", self.mime_type):
            raise InvalidInputError("A valid input media type is required.")

    @property
    def data(self) -> bytes:
        return self.content


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    id: str
    label: str
    adapter: str
    base_url: str | None
    operations: tuple[str, ...]
    auth_header: str = "Authorization"
    auth_prefix: str = "Bearer "
    credential_env: str | None = None
    docs_url: str = ""
    access: str = "api"
    notes: str = ""
    catalog_path: str | None = None
    auth_optional: bool = False
    required_options: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not isinstance(self.adapter, str) or not _ID.fullmatch(self.id) or not _ID.fullmatch(self.adapter):
            raise InvalidInputError("Invalid provider identity or adapter family.")
        if any(not isinstance(op, str) or not _ID.fullmatch(op) for op in self.operations):
            raise InvalidInputError("Invalid provider operation.")
        if not isinstance(self.auth_header, str) or not re.fullmatch(r"[A-Za-z0-9-]+", self.auth_header):
            raise InvalidInputError("Invalid provider authentication header.")
        object.__setattr__(self, "operations", tuple(self.operations))
        object.__setattr__(self, "required_options", tuple(self.required_options))
        object.__setattr__(self, "allowed_hosts", tuple(self.allowed_hosts))

    @property
    def credential_ref(self) -> str:
        return "secret://providers/" + self.id

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    provider: str
    operation: str
    model: str = ""
    inputs: Mapping[str, Any] = field(default_factory=dict, repr=False)
    parameters: Mapping[str, Any] = field(default_factory=dict, repr=False)
    files: Mapping[str, InputFile] = field(default_factory=dict, repr=False)
    timeout_seconds: float = 120.0
    max_response_bytes: int = 16 * 1024 * 1024

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not _ID.fullmatch(self.provider):
            raise InvalidInputError("A canonical provider identity is required.")
        if not isinstance(self.operation, str) or not _ID.fullmatch(self.operation):
            raise InvalidInputError("A named inference operation is required.")
        if self.operation == "model_generation":
            object.__setattr__(self, "operation", "model_3d")
        if not isinstance(self.model, str) or len(self.model) > 512 or any(ord(c) < 32 for c in self.model):
            raise InvalidInputError("Invalid model identifier.")
        if not isinstance(self.inputs, Mapping) or not isinstance(self.parameters, Mapping):
            raise InvalidInputError("Inputs and parameters must be JSON objects.")
        if self.inputs.keys() & self.parameters.keys():
            raise InvalidInputError("Inputs and parameters must not shadow each other.")
        for name in ("inputs", "parameters"):
            object.__setattr__(self, name, json_copy(dict(getattr(self, name))))
        if not isinstance(self.files, Mapping) or len(self.files) > 32 or any(
            not isinstance(k, str) or not re.fullmatch(r"[A-Za-z0-9_.\[\]-]{1,100}", k)
            or not isinstance(v, InputFile) for k, v in self.files.items()
        ):
            raise InvalidInputError("Files require named InputFile values.")
        if sum(len(f.content) for f in self.files.values()) > MAX_TRANSFER_BYTES:
            raise InvalidInputError("Total input files exceed the request byte bound.")
        object.__setattr__(self, "files", dict(self.files))
        if type(self.timeout_seconds) not in (int, float) or not math.isfinite(self.timeout_seconds) or not 0.1 <= self.timeout_seconds <= 86400:
            raise InvalidInputError("Timeout must be between 0.1 seconds and one day.")
        if type(self.max_response_bytes) is not int or not 1 <= self.max_response_bytes <= MAX_TRANSFER_BYTES:
            raise InvalidInputError("Invalid response byte bound.")

    def payload(self) -> dict[str, Any]:
        return copy.deepcopy({**self.inputs, **self.parameters})

    @property
    def fingerprint(self) -> str:
        return content_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider, "operation": self.operation, "model": self.model,
            "inputs": copy.deepcopy(dict(self.inputs)), "parameters": copy.deepcopy(dict(self.parameters)),
            "files": {name: {"filename": f.filename, "mime_type": f.mime_type,
                "size_bytes": len(f.content), "sha256": hashlib.sha256(f.content).hexdigest()}
                for name, f in self.files.items()},
            "timeout_seconds": self.timeout_seconds, "max_response_bytes": self.max_response_bytes,
        }


@dataclass(frozen=True, slots=True)
class PreparedRequest:
    method: str
    path: str
    json: Any = field(default=None, repr=False)
    params: Mapping[str, Any] | None = field(default=None, repr=False)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    content: bytes | None = field(default=None, repr=False)
    files: Mapping[str, InputFile] = field(default_factory=dict, repr=False)
    response_format: str = "json"

    def __post_init__(self) -> None:
        if self.method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
            raise InvalidInputError("Unsupported request method.")
        if not isinstance(self.path, str) or not self.path or len(self.path) > 4096:
            raise InvalidInputError("A bounded request path is required.")
        if self.response_format not in {"json", "binary", "text", "sse"}:
            raise InvalidInputError("Invalid response format.")


@dataclass(frozen=True, slots=True)
class Artifact:
    uri: str | None = None
    data: bytes | None = field(default=None, repr=False)
    mime_type: str | None = None
    kind: str = "file"

    def __post_init__(self) -> None:
        if self.uri is not None and (not isinstance(self.uri, str) or len(self.uri) > 8192):
            raise InvalidInputError("Artifact URI must be a bounded string.")
        if self.data is not None and (not isinstance(self.data, bytes) or len(self.data) > MAX_TRANSFER_BYTES):
            raise InvalidInputError("Artifact bytes exceed the supported transfer bound.")

    def to_dict(self, *, include_data: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {"uri": self.uri, "mime_type": self.mime_type, "kind": self.kind}
        if self.data is not None:
            result["size_bytes"] = len(self.data)
            result["sha256"] = hashlib.sha256(self.data).hexdigest()
            if include_data:
                result["base64"] = base64.b64encode(self.data).decode("ascii")
        return result


@dataclass(frozen=True, slots=True)
class InferenceResult:
    provider: str
    operation: str
    model: str = ""
    status: str = "succeeded"
    job_id: str | None = None
    output: Any = field(default=None, repr=False)
    artifacts: tuple[Artifact, ...] = ()
    usage: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.status not in JOB_STATES:
            raise InvalidInputError("Invalid normalized job status.")
        if any(not isinstance(value, str) or not _ID.fullmatch(value) for value in (self.provider, self.operation)):
            raise InvalidInputError("Invalid result provider or operation.")
        if self.job_id is not None and (not isinstance(self.job_id, str) or not 1 <= len(self.job_id) <= 512 or any(ord(c) < 32 for c in self.job_id)):
            raise InvalidInputError("Invalid provider job identifier.")
        if any(not isinstance(a, Artifact) for a in self.artifacts):
            raise InvalidInputError("Results require typed artifact descriptors.")
        object.__setattr__(self, "artifacts", tuple(self.artifacts))
        object.__setattr__(self, "usage", json_copy(dict(self.usage)))
        object.__setattr__(self, "metadata", json_copy(dict(self.metadata)))

    @property
    def done(self) -> bool:
        return self.status in TERMINAL_STATES

    def to_dict(self, *, include_data: bool = False) -> dict[str, Any]:
        output = self.output
        if isinstance(output, bytes):
            output = {"size_bytes": len(output), "sha256": hashlib.sha256(output).hexdigest()}
        return {"provider": self.provider, "operation": self.operation, "model": self.model,
            "status": self.status, "job_id": self.job_id, "output": copy.deepcopy(output),
            "artifacts": [a.to_dict(include_data=include_data) for a in self.artifacts],
            "usage": copy.deepcopy(dict(self.usage)), "metadata": copy.deepcopy(dict(self.metadata))}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> InferenceResult:
        """Restore a saved job/result without executing or downloading anything."""
        if not isinstance(value, Mapping):
            raise InvalidInputError("A result object is required.")
        fields = dict(value)
        if set(fields) - set(cls.__dataclass_fields__):
            raise InvalidInputError("Unknown serialized result fields.")
        artifacts = []
        for record in fields.pop("artifacts", []):
            if not isinstance(record, dict):
                raise InvalidInputError("Invalid serialized artifact.")
            try:
                data = base64.b64decode(record["base64"], validate=True) if "base64" in record else None
            except (ValueError, TypeError):
                raise InvalidInputError("Invalid artifact base64.") from None
            if data is not None and (("size_bytes" in record and record["size_bytes"] != len(data)) or
                    ("sha256" in record and record["sha256"] != hashlib.sha256(data).hexdigest())):
                raise InvalidInputError("Serialized artifact integrity check failed.")
            artifacts.append(Artifact(record.get("uri"), data, record.get("mime_type"), record.get("kind", "file")))
        try:
            return cls(**fields, artifacts=tuple(artifacts))
        except TypeError:
            raise InvalidInputError("Serialized result is missing required fields.") from None


@dataclass(frozen=True, slots=True)
class AccessPlan:
    provider: str
    access: str
    executable: bool
    operations: tuple[str, ...]
    url: str
    instructions: str

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class ProviderModel:
    provider: str
    id: str
    name: str
    operations: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {"provider": self.provider, "id": self.id, "name": self.name,
                "operations": list(self.operations), "metadata": copy.deepcopy(dict(self.metadata))}
