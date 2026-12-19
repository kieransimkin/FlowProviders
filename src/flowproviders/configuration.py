"""Public configuration schemas and opaque secret references for hosted services."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

from .compatible_services import (
    CompatibleService,
    compatible_credential_variable,
    is_compatible_provider,
)
from .errors import CapabilityUnavailableError, InvalidInputError

PROVIDER_ENVIRONMENT = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "xai": "XAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "evolink": "EVOLINK_API_KEY",
}


class SecretStore(Protocol):
    """Host-provided encrypted vault or the library's authenticated encrypted store."""

    def get(self, name: str) -> str | None: ...
    def set(self, name: str, value: str) -> None: ...
    def delete(self, name: str) -> bool: ...


def provider_credential_variable(provider: str) -> str:
    if provider in PROVIDER_ENVIRONMENT:
        return PROVIDER_ENVIRONMENT[provider]
    if is_compatible_provider(provider):
        return compatible_credential_variable(provider)
    from .catalog import get_provider
    spec = get_provider(provider)
    return spec.credential_env or spec.id.upper().replace("-", "_") + "_API_KEY"


def credential_account(provider: str) -> str:
    provider_credential_variable(provider)  # Validate the provider before making a vault key.
    return "providers." + provider


def credential_reference(provider: str) -> str:
    credential_account(provider)
    return "secret://providers/" + provider


def valid_api_key(value: object) -> str:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 4096
        or any(not 33 <= ord(char) <= 126 for char in value)
    ):
        raise InvalidInputError("API key must be a bounded visible ASCII token.")
    return value


@dataclass(frozen=True, slots=True)
class ConfigurationVariable:
    name: str
    kind: Literal["string", "url", "choice"]
    description: str
    required: bool = True
    secret: bool = False
    encrypted: bool = False
    environment_variable: str | None = None
    secret_reference: str | None = None
    default: str | None = None
    choices: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.secret and (not self.encrypted or self.default is not None):
            raise InvalidInputError(
                "Secret variables require encrypted storage and no literal default."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def configuration_schema(provider: str) -> tuple[ConfigurationVariable, ...]:
    spec = None
    if provider not in PROVIDER_ENVIRONMENT and not is_compatible_provider(provider):
        from .catalog import get_provider
        spec = get_provider(provider)
        if spec.adapter in {"external", "retired", "unavailable"}:
            return ()
    variables = [
        ConfigurationVariable(
            "api_key",
            "string",
            "Provider API credential",
            required=not (spec is not None and spec.auth_optional),
            secret=True,
            encrypted=True,
            environment_variable=provider_credential_variable(provider),
            secret_reference=credential_reference(provider),
        ),
    ]
    if is_compatible_provider(provider):
        variables.extend(
            (
                ConfigurationVariable("base_url", "url", "Operator-approved API root"),
                ConfigurationVariable(
                    "output_limit_field",
                    "choice",
                    "Compatible Chat Completions output bound",
                    required=False,
                    default="max_tokens",
                    choices=("max_tokens", "max_completion_tokens"),
                ),
            )
        )
    elif spec is not None:
        for name in spec.required_options:
            variables.append(ConfigurationVariable(name, "url" if name == "endpoint_url" else "string",
                "Operator endpoint" if name == "endpoint_url" else "Provider option " + name))
        if spec.adapter == "gradio":
            variables.append(ConfigurationVariable("api_name", "string", "Named Gradio endpoint from View API"))
    return tuple(variables)


def resolve_provider_secret(
    reference: str, *, store: SecretStore, environment: Mapping[str, str] | None = None
) -> str:
    if not isinstance(reference, str) or not reference.startswith("secret://providers/"):
        raise InvalidInputError("Unknown provider credential reference.")
    provider = reference.removeprefix("secret://providers/")
    variable = provider_credential_variable(provider)
    value = (os.environ if environment is None else environment).get(variable)
    if not value:
        try:
            value = store.get(credential_account(provider))
        except CapabilityUnavailableError:
            raise CapabilityUnavailableError(
                f"Unlock the native credential store or set {variable} explicitly."
            ) from None
    try:
        return valid_api_key(value)
    except InvalidInputError:
        raise CapabilityUnavailableError(
            f"A valid {variable} or corresponding native credential is required."
        ) from None


@dataclass(frozen=True, slots=True)
class ProviderConfiguration:
    """Validated public options. API keys are never retained in this object."""

    provider: str
    service: CompatibleService | None = None
    _store: SecretStore | None = field(default=None, repr=False, compare=False)
    options: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        provider_credential_variable(self.provider)
        if is_compatible_provider(self.provider):
            if self.service is None or self.service.id != self.provider:
                raise InvalidInputError("Compatible configuration requires its exact API root.")
        elif self.service is not None:
            raise InvalidInputError("Built-in provider destinations are fixed.")
        public = dict(self.options)
        allowed = {v.name for v in configuration_schema(self.provider)} - {"api_key", "base_url", "output_limit_field"}
        if set(public) - allowed or any(not isinstance(v, str) for v in public.values()):
            raise InvalidInputError("Unsupported public provider options.")
        if public.get("endpoint_url"):
            from .universal_transport import checked_url
            checked_url(public["endpoint_url"], loopback=True)
        object.__setattr__(self, "options", public)

    @classmethod
    def configure(
        cls, provider: str, values: Mapping[str, str], *, store: SecretStore
    ) -> ProviderConfiguration:
        if provider not in PROVIDER_ENVIRONMENT and not is_compatible_provider(provider):
            from .catalog import get_provider
            provider = get_provider(provider).id
        if set(values) - {item.name for item in configuration_schema(provider)}:
            raise InvalidInputError("Unsupported provider configuration variable.")
        service = None
        if is_compatible_provider(provider):
            service = CompatibleService(
                provider, values.get("base_url", ""), values.get("output_limit_field", "max_tokens")
            )
        options = {k: v for k, v in values.items() if k not in {"api_key", "base_url", "output_limit_field"}}
        config = cls(provider, service, store, options)
        # Validate public options before mutating the vault. Omission preserves a key.
        if "api_key" in values:
            store.set(credential_account(provider), valid_api_key(values["api_key"]))
        return config

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "api_key_ref": credential_reference(self.provider),
            "options": self.service.to_dict() if self.service else dict(self.options),
        }

    def resolve_secret(self, reference: str) -> str:
        if reference != credential_reference(self.provider) or self._store is None:
            raise CapabilityUnavailableError(
                "Provider credential is not configured for this reference."
            )
        return resolve_provider_secret(reference, store=self._store)

    def compatible_service(self, provider: str) -> CompatibleService:
        if provider != self.provider or self.service is None:
            raise InvalidInputError("Compatible service is not configured for this provider.")
        return self.service
