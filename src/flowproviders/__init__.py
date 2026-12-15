"""Standalone, bounded hosted model provider transports and discovery."""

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
]
