"""
antigravity/core/llm/providers.py
Configuración de clientes LLM via Groq API.

Tres modelos con roles diferenciados:
  - router_llm:     7B — decisiones de routing rápidas (~50ms)
  - coder_llm:      70B — razonamiento pesado y generación de código
  - summarizer_llm: 7B — compresión de contexto
"""

from __future__ import annotations

from functools import lru_cache

from langchain_openai import ChatOpenAI

from config import settings


@lru_cache(maxsize=1)
def get_router_llm() -> ChatOpenAI:
    """Modelo 7B/8B para routing. Temperature 0 para determinismo."""
    return ChatOpenAI(
        model=settings.router_model,
        api_key=settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
        max_tokens=256,
        request_timeout=15,
    )


@lru_cache(maxsize=1)
def get_coder_llm() -> ChatOpenAI:
    """Modelo 70B para generación de código y razonamiento."""
    return ChatOpenAI(
        model=settings.coder_model,
        api_key=settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.1,
        max_tokens=4096,
        request_timeout=120,
    )


@lru_cache(maxsize=1)
def get_summarizer_llm() -> ChatOpenAI:
    """Modelo 7B/8B para compresión de contexto."""
    return ChatOpenAI(
        model=settings.summarizer_model,
        api_key=settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
        max_tokens=1024,
        request_timeout=30,
    )
