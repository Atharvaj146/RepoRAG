"""Free-tier LLM client (OpenRouter `:free` models or Groq) with an on-disk cache.

Env:
  OPENROUTER_API_KEY  (preferred)  or  GROQ_API_KEY
  REPOGRAPH_MODELS    optional comma-separated model list overriding the defaults
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import requests

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "llm"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
GROQ_URL = "https://api.groq.com/openai/v1"
OPENROUTER_FREE = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "meta/muse-ember-1.1:free",
]
GROQ_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]


class LLMError(RuntimeError):
    pass


class QuotaExceeded(LLMError):
    """Daily free-tier limit reached: trying other models would only burn more requests."""


LAST_CACHED = False  # whether the most recent chat() call was served from the disk cache


def _provider() -> tuple[str, str, list[str]]:
    custom = [m.strip() for m in os.environ.get("REPOGRAPH_MODELS", "").split(",") if m.strip()]
    if os.environ.get("OPENROUTER_API_KEY"):
        return OPENROUTER_URL, os.environ["OPENROUTER_API_KEY"], custom or OPENROUTER_FREE
    if os.environ.get("GROQ_API_KEY"):
        return GROQ_URL, os.environ["GROQ_API_KEY"], custom or GROQ_MODELS
    raise LLMError("Set OPENROUTER_API_KEY (or GROQ_API_KEY) to generate answers.")


def available() -> bool:
    return bool(os.environ.get("OPENROUTER_API_KEY") or os.environ.get("GROQ_API_KEY"))


def _discover_free_models() -> list[str]:
    try:
        data = requests.get(f"{OPENROUTER_URL}/models", timeout=20).json()["data"]
        free = [m for m in data if m["id"].endswith(":free")]
        free.sort(key=lambda m: -m.get("context_length", 0))
        return [m["id"] for m in free]
    except Exception:
        return []


def chat(messages: list[dict], temperature: float = 0.0, max_tokens: int = 1200,
         use_cache: bool = True) -> tuple[str, str]:
    """Return (text, model). Cached on disk by request content."""
    global LAST_CACHED
    key = hashlib.sha256(json.dumps([messages, temperature, max_tokens], sort_keys=True).encode()).hexdigest()
    path = CACHE_DIR / f"{key}.json"
    if use_cache and path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        LAST_CACHED = True
        return d["text"], d["model"]
    LAST_CACHED = False

    from openai import OpenAI
    base_url, api_key, models = _provider()
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=90, max_retries=1)
    tried, errors = [], []
    candidates = list(models)
    discovered = False
    while candidates:
        model = candidates.pop(0)
        tried.append(model)
        try:
            resp = client.chat.completions.create(model=model, messages=messages,
                                                  temperature=temperature, max_tokens=max_tokens)
            text = (resp.choices[0].message.content or "").strip()
            if not text:
                raise LLMError("empty response")
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"text": text, "model": model}), encoding="utf-8")
            return text, model
        except Exception as e:  # rate limit, model removed, provider error -> next model
            msg = str(e).lower()
            if getattr(e, "status_code", None) == 429 and ("per-day" in msg or "per day" in msg):
                raise QuotaExceeded(f"Daily free-model limit reached ({model}).") from e
            errors.append(f"{model}: {type(e).__name__}: {str(e)[:160]}")
        if not candidates and not discovered and base_url == OPENROUTER_URL:
            discovered = True
            candidates = [m for m in _discover_free_models() if m not in tried][:4]
    raise LLMError("All models failed:\n" + "\n".join(errors))
