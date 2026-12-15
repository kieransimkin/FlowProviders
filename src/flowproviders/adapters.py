"""One bound adapter per provider identity, with common metadata and cost methods."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol
from uuid import UUID

from .compatible_services import CompatibleService, is_compatible_provider
from .configuration import ConfigurationVariable, configuration_schema
from .contracts import (
    CATALOG_ORIGINS,
    DEFAULT_PROTOCOLS,
    OLLAMA_CPU_PROVIDER,
    ORIGINS,
    CatalogModel,
    ProviderEvent,
    ProviderRequest,
    allowed_protocols,
    model_name,
    provider_name,
)
from .errors import InvalidInputError, ScopeDeniedError
from .pricing import ModelPrice, PriceBook

if TYPE_CHECKING:
    from .client import HostedProviderClient


@dataclass(frozen=True, slots=True)
class ProviderDefinition:
    id: str
    label: str
    origin: str
    catalog_url: str
    protocol: str
    protocols: tuple[str, ...]
    auth_header: str = "Authorization"
    auth_prefix: str = "Bearer "
    catalog_records: str = "data"
    page_parameter: str = "after_id"
    page_size_parameter: str | None = None
    pricing_url: str = ""

    def headers(self, key: str, *, sse: bool = False) -> dict[str, str]:
        headers = {
            "Accept": "text/event-stream" if sse else "application/json",
            self.auth_header: self.auth_prefix + key,
        }
        if self.id == "anthropic":
            headers["anthropic-version"] = "2023-06-01"
        return headers

    def config_schema(self) -> tuple[ConfigurationVariable, ...]:
        return configuration_schema(self.id)


_LABELS = {
    "anthropic": "Anthropic (Claude)",
    "openai": "OpenAI",
    "xai": "xAI (Grok)",
    "gemini": "Google Gemini",
    "evolink": "EvoLink",
}
_PRICE_URLS = {
    "anthropic": "https://platform.claude.com/docs/en/about-claude/pricing",
    "openai": "https://openai.com/api/pricing/",
    "xai": "https://docs.grok.com/developers/rest-api-reference/inference/models",
    "gemini": "https://ai.google.dev/gemini-api/docs/pricing",
    "evolink": "https://evolink.ai/pricing",
}


def provider_definition(
    provider: str, service: CompatibleService | None = None
) -> ProviderDefinition:
    provider_name(provider)
    if provider == OLLAMA_CPU_PROVIDER:
        raise InvalidInputError("The local Ollama transport is not a hosted adapter.")
    if is_compatible_provider(provider):
        if service is None or service.id != provider:
            raise ScopeDeniedError("Compatible service requires its operator-approved API root.")
        return ProviderDefinition(
            provider,
            provider,
            service.base_url,
            service.base_url + "/models",
            "chat_completions",
            ("chat_completions",),
        )
    if service is not None:
        raise InvalidInputError("Built-in provider destinations cannot be overridden.")
    gemini = provider == "gemini"
    anthropic = provider == "anthropic"
    return ProviderDefinition(
        provider,
        _LABELS[provider],
        ORIGINS[provider],
        CATALOG_ORIGINS[provider] + ("/v1beta/models" if gemini else "/v1/models"),
        DEFAULT_PROTOCOLS[provider],
        tuple(sorted(allowed_protocols(provider))),
        auth_header="x-goog-api-key" if gemini else "x-api-key" if anthropic else "Authorization",
        auth_prefix="" if gemini or anthropic else "Bearer ",
        catalog_records="models" if gemini else "data",
        page_parameter="pageToken" if gemini else "after_id",
        page_size_parameter="pageSize" if gemini else "limit" if anthropic else None,
        pricing_url=_PRICE_URLS[provider],
    )


class ModelProvider(Protocol):
    """Public provider adapter contract; no dependency on Potbot's agent runtime."""

    @property
    def definition(self) -> ProviderDefinition: ...
    def configuration_schema(self) -> tuple[ConfigurationVariable, ...]: ...
    def list_models(self) -> list[CatalogModel]: ...
    def get_model_cost(
        self, model: str, *, catalog: Sequence[CatalogModel] | None = None
    ) -> ModelPrice | None: ...
    def stream(
        self,
        request: ProviderRequest,
        operation_id: UUID,
        cancelled: Callable[[], bool] | None = None,
        *,
        before_dispatch: Callable[[], None] | None = None,
    ) -> Iterator[ProviderEvent]: ...
    def stop(self, operation_id: UUID) -> bool: ...


class ProviderAdapter:
    """Bound native or compatible provider. Discovery never authorizes generation."""

    def __init__(
        self,
        client: HostedProviderClient,
        definition: ProviderDefinition,
        prices: PriceBook | None = None,
    ) -> None:
        self._client, self._definition, self._prices = client, definition, prices

    @property
    def definition(self) -> ProviderDefinition:
        return self._definition

    def configuration_schema(self) -> tuple[ConfigurationVariable, ...]:
        return self.definition.config_schema()

    def list_models(self) -> list[CatalogModel]:
        models = self._client.list_models(self.definition.id)
        if self._prices is not None:
            models = [
                replace(model, pricing=self._prices.get(model.provider, model.model))
                if model.pricing is None
                else model
                for model in models
            ]
        return models

    def get_model_cost(
        self, model: str, *, catalog: Sequence[CatalogModel] | None = None
    ) -> ModelPrice | None:
        model_name(model)
        for entry in self.list_models() if catalog is None else catalog:
            if entry.provider == self.definition.id and entry.model == model:
                return entry.pricing or (
                    self._prices.get(entry.provider, model) if self._prices else None
                )
        return None

    def stream(
        self,
        request: ProviderRequest,
        operation_id: UUID,
        cancelled: Callable[[], bool] | None = None,
        *,
        before_dispatch: Callable[[], None] | None = None,
    ) -> Iterator[ProviderEvent]:
        if request.selection.provider != self.definition.id:
            raise ScopeDeniedError("Request provider does not match the bound adapter.")
        return self._client.stream(
            request, operation_id, cancelled, before_dispatch=before_dispatch
        )

    def stop(self, operation_id: UUID) -> bool:
        return self._client.stop(operation_id)
