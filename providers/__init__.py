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
        "is_free": True,
        "label": "Groq (Free & Ultra Fast)",
        # Groq's free tier for llama-3.3-70b-versatile caps at 12,000 tokens/minute;
        # stay a margin under that so we throttle ourselves before Groq does (and bills for it).
        "max_total_tokens": 11000,
        "tokens_per_minute": 11000,
        "max_completion_tokens": 1024,
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "model_env": "OPENROUTER_MODEL",
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "is_free": True,
        "label": "OpenRouter (Free Models)",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        "default_model": "gemini-2.0-flash",
        "is_free": True,
        "label": "Google Gemini (Free Tier)",
    },
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "NVIDIA_API_KEY",
        "model_env": "NVIDIA_MODEL",
        "default_model": "meta/llama-3.1-70b-instruct",
        "is_free": True,
        "label": "NVIDIA NIM (Free Credits)",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "model_env": "OPENAI_MODEL",
        "default_model": "gpt-4o-mini",
        "is_free": False,
        "label": "OpenAI GPT-4o Mini",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "model_env": "DEEPSEEK_MODEL",
        "default_model": "deepseek-chat",
        "is_free": False,
        "label": "DeepSeek-V3",
    },
}


def _int_env(name: str, default: int | None) -> int | None:
    value = os.getenv(name)
    return int(value) if value else default


def create_provider(provider_name: str | None = None) -> BaseLLMProvider:
    provider_name = (provider_name or os.getenv("MODEL_PROVIDER") or "groq").lower()
    if provider_name == "anthropic":
        return AnthropicProvider()
    if provider_name == "ollama":
        return OllamaProvider()
    if provider_name in _OPENAI_COMPATIBLE_BACKENDS:
        backend = _OPENAI_COMPATIBLE_BACKENDS[provider_name]
        prefix = provider_name.upper()
        return OpenAICompatibleProvider(
            base_url=backend["base_url"],
            api_key=os.getenv(backend["api_key_env"]),
            model=os.getenv(backend["model_env"], backend["default_model"]),
            label=provider_name,
            max_total_tokens=_int_env(f"{prefix}_MAX_TOTAL_TOKENS", backend.get("max_total_tokens")),
            tokens_per_minute=_int_env(f"{prefix}_TOKENS_PER_MINUTE", backend.get("tokens_per_minute")),
            max_completion_tokens=_int_env(f"{prefix}_MAX_COMPLETION_TOKENS", backend.get("max_completion_tokens")),
        )
    raise ValueError(f"Unsupported provider: {provider_name}")
