"""Standalone, bounded hosted model provider transports and discovery."""

from typing import TYPE_CHECKING, Any

from .adapters import ModelProvider, ProviderAdapter, ProviderDefinition, provider_definition
from .client import HostedProviderClient
from .compatible_services import CompatibleService
from .configuration import (
    ConfigurationVariable,
    ProviderConfiguration,
    SecretStore,
    configuration_schema,
    credential_reference,
)
from .contracts import (
    PROVIDERS,
    CatalogModel,
    OutputSpec,
    ProviderAPIError,
    ProviderCompleted,
    ProviderEvent,
    ProviderRequest,
    ProviderSelection,
    ProviderTextDelta,
    ProviderUsage,
    is_known_non_text_model,
)
from .encrypted_store import EncryptedSecretStore
from .pricing import ModelPrice, PriceBook
from .catalog import access_routes, get_provider, list_providers
from .bridge_server import BridgeApplication
from .universal_types import AccessPlan, Artifact, InferenceRequest, InferenceResult, InputFile, ProviderModel, ProviderSpec

# Hosts also use the shared errors and contracts in strictly offline processes.
# Only loading the universal client requires the HTTP transport.
if TYPE_CHECKING:
    from .universal import JobWaitCancelled, JobWaitTimeout, UniversalAdapter, UniversalProviderClient


def __getattr__(name: str) -> Any:
    if name in {"JobWaitCancelled", "JobWaitTimeout", "UniversalAdapter", "UniversalProviderClient"}:
        from . import universal

        value = getattr(universal, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))


__all__ = [
    "PROVIDERS",
    "CatalogModel",
    "CompatibleService",
    "ConfigurationVariable",
    "EncryptedSecretStore",
    "HostedProviderClient",
    "ModelPrice",
    "ModelProvider",
    "OutputSpec",
    "PriceBook",
    "ProviderAPIError",
    "ProviderAdapter",
    "ProviderCompleted",
    "ProviderConfiguration",
    "ProviderDefinition",
    "ProviderEvent",
    "ProviderRequest",
    "ProviderSelection",
    "ProviderTextDelta",
    "ProviderUsage",
    "SecretStore",
    "configuration_schema",
    "credential_reference",
    "provider_definition",
    "is_known_non_text_model",
    "AccessPlan", "Artifact", "BridgeApplication", "InferenceRequest", "InferenceResult", "InputFile",
    "JobWaitCancelled", "JobWaitTimeout", "ProviderModel", "ProviderSpec",
    "UniversalAdapter", "UniversalProviderClient", "access_routes", "get_provider", "list_providers",
]
