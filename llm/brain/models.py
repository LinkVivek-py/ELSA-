from __future__ import annotations

import logging
import os
import time
from functools import lru_cache
from typing import Any, cast

from .config import BrainConfig, BrainModelRoleConfig, load_brain_config

logger = logging.getLogger(__name__)

try:
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except Exception:
    ChatGoogleGenerativeAI = None

try:
    from langchain_ollama import ChatOllama as LangChainOllama
except Exception:
    LangChainOllama = None

try:
    from langchain_community.chat_models import ChatOllama as CommunityChatOllama
except Exception:
    CommunityChatOllama = None

_RETRYABLE_SUBSTRINGS = (
    "rate_limit",
    "429",
    "503",
    "overloaded",
    "capacity",
    "too many requests",
    "resource_exhausted",
    "quota",
    "tokens per minute",
    "request too large",
    "high demand",
    "temporarily unavailable",
    "connection error",
)


class ResilientLLM:
    def __init__(self, primary, fallback=None, max_retries: int = 2, provider_name: str = "unknown"):
        self._primary = primary
        self._fallback = fallback
        self._max_retries = max_retries
        self._provider_name = provider_name

    def __getattr__(self, name):
        return getattr(self._primary, name)

    def invoke(self, *args, **kwargs):
        last_exc = None
        for attempt in range(self._max_retries + 1):
            try:
                return self._primary.invoke(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                if not _is_retryable(exc):
                    logger.warning("[LLM] Non-retryable error on %s: %s", self._provider_name, str(exc)[:200])
                    break
                wait = min(2 ** attempt, 8)
                logger.warning(
                    "[LLM] Retryable error on %s (attempt %d/%d), waiting %.1fs: %s",
                    self._provider_name,
                    attempt + 1,
                    self._max_retries + 1,
                    wait,
                    str(exc)[:150],
                )
                time.sleep(wait)

        if self._fallback is not None:
            logger.info("[LLM] Falling back from %s to alternate provider", self._provider_name)
            return self._fallback.invoke(*args, **kwargs)

        if last_exc:
            raise last_exc

    def bind_tools(self, tools, **kwargs):
        bound_primary = self._primary.bind_tools(tools, **kwargs)
        bound_fallback = None
        if self._fallback is not None and hasattr(self._fallback, "bind_tools"):
            try:
                bound_fallback = self._fallback.bind_tools(tools, **kwargs)
            except Exception:
                bound_fallback = None
        return ResilientLLM(
            bound_primary,
            bound_fallback,
            max_retries=self._max_retries,
            provider_name=self._provider_name,
        )

    def with_structured_output(self, *args, **kwargs):
        structured_primary = self._primary.with_structured_output(*args, **kwargs)
        structured_fallback = None
        if self._fallback is not None and hasattr(self._fallback, "with_structured_output"):
            try:
                structured_fallback = self._fallback.with_structured_output(*args, **kwargs)
            except Exception:
                structured_fallback = None
        return ResilientLLM(
            structured_primary,
            structured_fallback,
            max_retries=self._max_retries,
            provider_name=self._provider_name,
        )


def _normalize_provider(provider: str | None, default: str = "google") -> str:
    normalized = (provider if provider is not None else default).strip().lower()
    if normalized == "gemini":
        return "google"
    return normalized


def _is_retryable(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(part in msg for part in _RETRYABLE_SUBSTRINGS)


def _build_groq(model: str, temperature: float):
    if ChatGroq is None:
        logger.error("langchain-groq is not installed")
        return None
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or not model:
        logger.error("GROQ_API_KEY and/or GROQ_MODEL not set")
        return None
    try:
        from pydantic import SecretStr

        api_key_param = SecretStr(api_key)
    except Exception:
        api_key_param = cast(Any, api_key)
    return ChatGroq(api_key=api_key_param, model=model, temperature=temperature)


def _build_google(model: str, temperature: float):
    if ChatGoogleGenerativeAI is None:
        logger.error("langchain-google-genai is not installed")
        return None
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key or not model:
        logger.error("GOOGLE_API_KEY (or GEMINI_API_KEY) and/or GOOGLE_MODEL not set")
        return None
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        max_retries=2,
    )


def _build_ollama(model: str, temperature: float):
    klass = LangChainOllama or CommunityChatOllama
    if klass is None:
        logger.error("Ollama support requires langchain-ollama or langchain_community")
        return None
    if not model:
        logger.error("OLLAMA_MODEL not set")
        return None
    kwargs: dict[str, Any] = {"model": model, "temperature": temperature}
    base_url = os.getenv("OLLAMA_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return klass(**kwargs)


def _provider_default_model(provider: str) -> str:
    provider = _normalize_provider(provider)
    if provider == "google":
        return os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")
    if provider == "groq":
        return os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    if provider == "ollama":
        return os.getenv("OLLAMA_MODEL", "gemma3:4b")
    return ""


class BrainModelRouter:
    def __init__(self, config: BrainConfig | None = None):
        self.config = config or load_brain_config()

    def get_role(self, role: str | None = None) -> BrainModelRoleConfig:
        role_name = role or self.config.models.default_role
        return self.config.models.roles.get(role_name) or self.config.models.roles[self.config.models.default_role]

    def build(self, role: str = "chat", temperature: float | None = None, provider: str | None = None, model: str | None = None):
        role_cfg = self.get_role(role)
        resolved_provider = _normalize_provider(provider or role_cfg.provider)
        resolved_model = model or role_cfg.model or _provider_default_model(resolved_provider)
        resolved_temperature = role_cfg.temperature if temperature is None else temperature

        primary = self._build_provider(resolved_provider, resolved_model, resolved_temperature)
        fallback = self._build_fallback(role_cfg, resolved_provider, resolved_temperature)

        if primary:
            return ResilientLLM(primary, fallback, max_retries=2, provider_name=f"{role}:{resolved_provider}")
        if fallback:
            logger.warning("Primary LLM unavailable for role=%s, using fallback only", role)
            return ResilientLLM(fallback, None, max_retries=2, provider_name=f"{role}:fallback")
        logger.error("No model available for role=%s", role)
        return None

    def _build_provider(self, provider: str, model: str, temperature: float):
        provider = _normalize_provider(provider)
        if provider == "google":
            return _build_google(model, temperature)
        if provider == "groq":
            return _build_groq(model, temperature)
        if provider == "ollama":
            return _build_ollama(model, temperature)
        logger.error("Unsupported model provider: %s", provider)
        return None

    def _build_fallback(self, role_cfg: BrainModelRoleConfig, primary_provider: str, temperature: float):
        fallback_provider = _normalize_provider(role_cfg.fallback_provider, default="")
        if not fallback_provider or fallback_provider == primary_provider:
            return None
        fallback_model = role_cfg.fallback_model or _provider_default_model(fallback_provider)
        try:
            return self._build_provider(fallback_provider, fallback_model, temperature)
        except Exception:
            return None


@lru_cache(maxsize=2)
def get_model_router() -> BrainModelRouter:
    return BrainModelRouter(load_brain_config())
