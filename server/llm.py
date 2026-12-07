"""Cliente minimo de OpenRouter (API compatible con OpenAI) para generar recetas."""
import os
import time

import requests

API_URL = "https://openrouter.ai/api/v1/chat/completions"


class LLMError(Exception):
    pass


def _models():
    primary = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
    fallback = os.getenv("OPENROUTER_FALLBACK_MODEL", "openrouter/free")
    return [primary] + ([fallback] if fallback and fallback != primary else [])


def chat(prompt, system=None, retries=1, timeout=30, budget=50, max_tokens=900):
    """Pide una respuesta al LLM sin superar `budget` segundos en total (Vercel corta a 60 s)."""
    deadline = time.monotonic() + budget
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise LLMError("OPENROUTER_API_KEY no configurada")

    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    for model in _models():
        for attempt in range(retries + 1):
            remaining = deadline - time.monotonic()
            if remaining < 5:
                raise LLMError("El modelo está tardando demasiado, intenta de nuevo")
            try:
                r = requests.post(
                    API_URL,
                    headers=headers,
                    json={"model": model, "messages": messages, "temperature": 0.4, "max_tokens": max_tokens},
                    timeout=min(timeout, remaining),
                )
            except requests.RequestException:
                break  # probar siguiente modelo
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(1.5 * (attempt + 1), max(0, deadline - time.monotonic() - 5)))
                continue
            if r.status_code != 200:
                break
            try:
                text = r.json()["choices"][0]["message"]["content"]
            except (KeyError, IndexError, ValueError):
                break
            if text and text.strip():
                return text.strip()
            break
    raise LLMError("El modelo no pudo generar la receta, intenta de nuevo")
