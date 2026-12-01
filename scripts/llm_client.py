from openai import OpenAI
from settings_run import config

_client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)


import os as _os
import re as _re

_THINK_ON = _os.getenv("LLM_THINK", "off").lower() in ("on", "1", "true")
_THINK_MAX_TOKENS = int(_os.getenv("LLM_THINK_MAX_TOKENS", "4096"))
_NO_THINK_OK = not _THINK_ON          
_THINK_RE = _re.compile(r"<think>.*?</think>", _re.DOTALL | _re.IGNORECASE)


def _strip_think(text: str) -> str:
    
    text = _THINK_RE.sub("", text or "")
    if "</think>" in text.lower():
        text = _re.split(r"</think>", text, flags=_re.IGNORECASE)[-1]
    return text.strip()


def call_llm(prompt: str, system: str = "", max_tokens: int = 512,
             stop: list[str] | None = None, temperature: float = 0.0) -> str:


    messages = []
          
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    global _NO_THINK_OK
    try:
        kwargs = dict(model=config.LLM_MODEL, max_tokens=max(max_tokens, _THINK_MAX_TOKENS) if _THINK_ON else max_tokens, messages=messages,
                      stop=stop, temperature=temperature)
        if _NO_THINK_OK:
            try:
                response = _client.chat.completions.create(**kwargs, extra_body={"reasoning_effort": "none"})
            except Exception:
                _NO_THINK_OK = False          
                response = _client.chat.completions.create(**kwargs)
        else:
            response = _client.chat.completions.create(**kwargs)
    except Exception as e:
        raise RuntimeError(
            f"Αποτυχία κλήσης στο LLM ({config.LLM_BASE_URL}, model={config.LLM_MODEL}). "
            f"Έλεγξε ότι τρέχει `ollama serve` και ότι έχεις κάνει `ollama pull {config.LLM_MODEL}`. "
            f"Αρχικό σφάλμα: {e}"
        )

    return _strip_think(response.choices[0].message.content or "")


# 
import time as _time

STATS = {"calls": 0, "seconds": 0.0}
_raw_call_llm = call_llm


def call_llm(*args, **kwargs):
    t = _time.perf_counter()
    try:
        return _raw_call_llm(*args, **kwargs)
    finally:
        STATS["calls"] += 1
        STATS["seconds"] += _time.perf_counter() - t


# [llm_fallback]
import contextlib as _contextlib


@_contextlib.contextmanager
def use_llm(model=None, base_url=None, api_key=None):
    
    global _client, _NO_THINK_OK
    old_client, old_model, old_flag = _client, config.LLM_MODEL, _NO_THINK_OK
    try:
        if base_url or api_key:
            _client = OpenAI(base_url=base_url or config.LLM_BASE_URL, api_key=api_key or config.LLM_API_KEY)
        if model:
            config.LLM_MODEL = model
        _NO_THINK_OK = not _THINK_ON          # η απόφαση για το reasoning_effort ισχύει ανά μοντέλο
        yield
    finally:
        _client, config.LLM_MODEL, _NO_THINK_OK = old_client, old_model, old_flag
