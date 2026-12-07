"""Cliente minimo de OpenRouter (API compatible con OpenAI) para generar recetas."""
import logging
import os
import time

import requests

log = logging.getLogger("llm")
API_URL = "https://openrouter.ai/api/v1/chat/completions"


class LLMError(Exception):
    pass


DEFAULT_FALLBACKS = "google/gemma-4-26b-a4b-it:free,nvidia/nemotron-3.5-super-vl:free,openrouter/free"


def _models():
    """Modelo principal + respaldos (coma-separados), sin repetir."""
    primary = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
    extra = os.getenv("OPENROUTER_FALLBACK_MODEL", DEFAULT_FALLBACKS).split(",")
    out = []
    for m in [primary, *extra]:
        m = m.strip()
        if m and m not in out:
            out.append(m)
    return out


def chat(prompt, system=None, retries=1, timeout=30, budget=50, max_tokens=1500):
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
                    json={"model": model, "messages": messages, "temperature": 0.4, "max_tokens": max_tokens, "reasoning": {"effort": "low"}},
                    timeout=min(timeout, remaining),
                )
            except requests.RequestException as e:
                log.warning("llm %s: error de red %s", model, type(e).__name__)
                break  # probar siguiente modelo
            log.warning("llm %s -> HTTP %s %.0fs restantes", model, r.status_code, deadline - time.monotonic())
            if r.status_code == 429:
                break  # rate limit del proveedor: probar de inmediato el siguiente modelo
            if r.status_code >= 500:
                time.sleep(min(1.5, max(0, deadline - time.monotonic() - 5)))
                continue
            if r.status_code != 200:
                log.warning("llm %s: %s", model, r.text[:200])
                break
            try:
                text = r.json()["choices"][0]["message"]["content"]
            except (KeyError, IndexError, ValueError):
                log.warning("llm %s: respuesta sin choices", model)
                break
            if text and text.strip():
                return text.strip()
            log.warning("llm %s: contenido vacio", model)
            break
    raise LLMError("El modelo no pudo generar la receta, intenta de nuevo")
