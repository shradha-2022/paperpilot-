"""
LLM provider abstraction for PaperPilot.
Supports Groq (cloud), Google Gemini (cloud), and Ollama (local fallback).
"""

from typing import Iterator, Optional
import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

from config import Settings, get_settings


class LLMConfigError(Exception):
    """Raised when an LLM provider is misconfigured or unavailable."""


def get_available_providers(settings: Optional[Settings] = None) -> dict[str, bool]:
    """
    Check which LLM providers are configured/reachable right now.
    Does not expose secret keys.
    """
    cfg = settings or get_settings()

    ollama_ok = False
    try:
        resp = requests.get(f"{cfg.ollama_base_url}/api/tags", timeout=0.35)
        ollama_ok = resp.status_code == 200
    except requests.RequestException:
        ollama_ok = False

    return {
        "groq": bool(cfg.groq_api_key and "your_groq" not in cfg.groq_api_key),
        "gemini": bool(cfg.gemini_api_key and "your_gemini" not in cfg.gemini_api_key),
        "ollama": ollama_ok,
    }


def get_llm(
    provider: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    allow_fallback: bool = True,
    settings: Optional[Settings] = None,
) -> BaseChatModel:
    """
    Factory that returns a LangChain BaseChatModel for the requested provider.
    Uses a fast path for configured cloud keys so local Ollama isn't probed on every call.
    """
    cfg = settings or get_settings()
    chosen = (provider or cfg.default_llm_provider).lower().strip()

    if chosen not in cfg.supported_providers:
        raise LLMConfigError(
            f"Unsupported provider '{chosen}'. Choose from {cfg.supported_providers}."
        )

    # Fast path for configured cloud providers
    if chosen == "groq" and cfg.groq_api_key and "your_groq" not in cfg.groq_api_key:
        return ChatGroq(
            api_key=cfg.groq_api_key,
            model=cfg.groq_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if chosen == "gemini" and cfg.gemini_api_key and "your_gemini" not in cfg.gemini_api_key:
        return ChatGoogleGenerativeAI(
            google_api_key=cfg.gemini_api_key,
            model=cfg.gemini_model,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

    availability = get_available_providers(cfg)

    if not availability.get(chosen, False):
        if not allow_fallback:
            raise LLMConfigError(
                f"Provider '{chosen}' is not configured or unreachable. "
                "Check your .env file or start Ollama."
            )
        fallback = next((p for p in cfg.supported_providers if availability.get(p)), None)
        if not fallback:
            raise LLMConfigError(
                "No LLM provider is available. Set GROQ_API_KEY or GEMINI_API_KEY in .env, "
                "or run Ollama locally."
            )
        chosen = fallback

    if chosen == "groq":
        return ChatGroq(
            api_key=cfg.groq_api_key,
            model=cfg.groq_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    if chosen == "gemini":
        return ChatGoogleGenerativeAI(
            google_api_key=cfg.gemini_api_key,
            model=cfg.gemini_model,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

    return ChatOllama(
        base_url=cfg.ollama_base_url,
        model=cfg.ollama_model,
        temperature=temperature,
    )


def generate_text(
    prompt: str,
    system_prompt: str = "You are PaperPilot, a rigorous and helpful research assistant.",
    provider: Optional[str] = None,
    temperature: float = 0.2,
) -> str:
    """Safe non-streaming LLM call wrapped with error handling."""
    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt),
    ]
    try:
        llm = get_llm(provider=provider, temperature=temperature)
        response = llm.invoke(messages)
        return str(response.content)
    except LLMConfigError:
        raise
    except Exception as exc:
        raise RuntimeError(f"LLM generation failed: {exc}") from exc


def stream_text(
    prompt: str,
    system_prompt: str = "You are PaperPilot, a rigorous and helpful research assistant.",
    provider: Optional[str] = None,
    temperature: float = 0.2,
) -> Iterator[str]:
    """Safe streaming LLM call yielding text chunks."""
    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt),
    ]
    try:
        llm = get_llm(provider=provider, temperature=temperature)
        for chunk in llm.stream(messages):
            if chunk.content:
                yield str(chunk.content)
    except LLMConfigError:
        raise
    except Exception as exc:
        raise RuntimeError(f"LLM streaming failed: {exc}") from exc