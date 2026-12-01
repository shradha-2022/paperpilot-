"""Unit tests for config and LLM provider abstraction."""

import pytest
from config import Settings
from core.llm import LLMConfigError, get_llm


def test_unsupported_provider_raises():
    cfg = Settings(groq_api_key="dummy", gemini_api_key="dummy")
    with pytest.raises(LLMConfigError):
        get_llm(provider="unknown_provider", settings=cfg)


def test_missing_keys_without_fallback_raises(monkeypatch):
    # Ensure no Ollama is detected and keys are empty
    monkeypatch.setattr(
        "core.llm.get_available_providers",
        lambda _cfg=None: {"groq": False, "gemini": False, "ollama": False},
    )
    cfg = Settings(groq_api_key="", gemini_api_key="")
    with pytest.raises(LLMConfigError):
        get_llm(provider="groq", allow_fallback=False, settings=cfg)


def test_fallback_selects_available_provider(monkeypatch):
    monkeypatch.setattr(
        "core.llm.get_available_providers",
        lambda _cfg=None: {"groq": False, "gemini": True, "ollama": False},
    )
    cfg = Settings(groq_api_key="", gemini_api_key="fake-gemini-key")
    llm = get_llm(provider="groq", allow_fallback=True, settings=cfg)
    assert llm.__class__.__name__ == "ChatGoogleGenerativeAI"