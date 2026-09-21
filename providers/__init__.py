import os

from .anthropic_provider import AnthropicProvider
from .base import (
    BaseLLMProvider,
    LLMResponse,
    ProviderError,
    ProviderUnavailable,
    ToolCall,
    ToolSpec,
    Usage,
)
from .ollama_provider import OllamaProvider
from .openai_compatible_provider import OpenAICompatibleProvider
from .registry import (
    SPECS,
    ConfigError,
    DataClass,
    PolicyViolation,
    ProviderRegistry,
    build_provider,
    load_routing_config,
    load_settings,
)
from .resilient import NoProviderAvailable, ProviderRouter, ResilientProvider, RetryConfig, UsageMeter


def create_provider(provider_name: str | None = None) -> BaseLLMProvider:
    """Build ONE bare provider straight from env (no routing, no retries, no
    policy checks). For the CLI and local experiments only — the web server
    goes through ProviderRouter, which is where the data-routing policy lives.
    Requires <PROVIDER>_MODEL: there are no default model ids."""
    provider_name = (provider_name or os.getenv("MODEL_PROVIDER") or "").lower()
    if not provider_name:
        raise ConfigError("MODEL_PROVIDER is not set")
    spec = SPECS.get(provider_name)
    if spec is None:
        raise ValueError(f"Unsupported provider: {provider_name}")
    return build_provider(spec, load_settings(spec, os.environ))
