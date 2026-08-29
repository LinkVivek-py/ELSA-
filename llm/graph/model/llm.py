"""
Central LLM routing for Sunday.

The graph asks for role-based models and the brain runtime decides whether that
role should use Gemini, Groq, or Ollama.
"""

import logging
import os

from llm.brain.models import ResilientLLM, get_model_router

logger = logging.getLogger(__name__)

CHEAP_LLM_MAX_INPUT_CHARS = int(os.getenv("CHEAP_LLM_MAX_INPUT_CHARS", "6000"))


def truncate_text(text: str, max_chars: int = CHEAP_LLM_MAX_INPUT_CHARS) -> str:
    if not text or len(text) <= max_chars:
        return text
    keep_start = int(max_chars * 0.4)
    keep_end = max_chars - keep_start - 30
    return text[:keep_start] + "\n\n[... truncated middle section ...]\n\n" + text[-keep_end:]


def get_llm(temperature: float = 0.8, provider: str | None = None, role: str = "chat", model: str | None = None):
    return get_model_router().build(role=role, temperature=temperature, provider=provider, model=model)


def get_cheap_llm(temperature: float = 0.2, model: str | None = None):
    return get_model_router().build(role="background", temperature=temperature, model=model)


def get_thinking_llm(temperature: float = 0.5, provider: str | None = None, model: str | None = None):
    return get_model_router().build(role="reasoning", temperature=temperature, provider=provider, model=model)


def get_multimodal_llm(temperature: float = 0.6, provider: str | None = None, model: str | None = None):
    return get_model_router().build(role="multimodal", temperature=temperature, provider=provider, model=model)


def get_llm_with_tools(temperature: float = 0.8, provider: str | None = None, role: str = "chat"):
    from llm.graph.tools.manager import get_all_tools

    llm = get_llm(temperature=temperature, provider=provider, role=role)
    if llm is None:
        logger.error("LLM could not be created; cannot bind tools")
        return None
    try:
        return llm.bind_tools(get_all_tools(), tool_choice="auto")
    except Exception as exc:
        logger.exception("Failed to bind tools: %s", exc)
        return None


__all__ = [
    "CHEAP_LLM_MAX_INPUT_CHARS",
    "ResilientLLM",
    "get_cheap_llm",
    "get_llm",
    "get_llm_with_tools",
    "get_multimodal_llm",
    "get_thinking_llm",
    "truncate_text",
]
