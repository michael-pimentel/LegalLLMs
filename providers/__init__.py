import os

from .base import BaseLLMProvider, LLMResponse, ToolCall, ToolSpec
from .anthropic_provider import AnthropicProvider
from .ollama_provider import OllamaProvider
from .openai_compatible_provider import OpenAICompatibleProvider

# OpenAI-compatible backends: adding a new one is just an entry here, not a new class.
_OPENAI_COMPATIBLE_BACKENDS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "model_env": "GROQ_MODEL",
        "default_model": "llama-3.3-70b-versatile",
    },
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "NVIDIA_API_KEY",
        "model_env": "NVIDIA_MODEL",
        "default_model": "meta/llama-3.1-70b-instruct",
    },
}


def create_provider(provider_name: str | None = None) -> BaseLLMProvider:
    provider_name = (provider_name or os.getenv("MODEL_PROVIDER") or "anthropic").lower()
    if provider_name == "anthropic":
        return AnthropicProvider()
    if provider_name == "ollama":
        return OllamaProvider()
    if provider_name in _OPENAI_COMPATIBLE_BACKENDS:
        backend = _OPENAI_COMPATIBLE_BACKENDS[provider_name]
        return OpenAICompatibleProvider(
            base_url=backend["base_url"],
            api_key=os.getenv(backend["api_key_env"]),
            model=os.getenv(backend["model_env"], backend["default_model"]),
            label=provider_name,
        )
    raise ValueError(f"Unsupported provider: {provider_name}")
