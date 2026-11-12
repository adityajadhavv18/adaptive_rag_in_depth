"""Every LLM call this build makes (answers, loop steps, grades), cached on disk so a re-run costs $0.

The key is the model, temperature and full prompt (plus "json" in JSON mode), so changing a prompt is a new call.
A cached reply keeps the tokens and time of the original call: costs and latencies stay the real ones. CACHED_MS
sums the original time of replies served from the cache, so a pipeline can add it back to the harness's live latency.
"""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from eval_harness import settings, traced_openai

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache" / "llm.json"
CACHED_MS = {"ms": 0.0}  # reset per question by the caller
_cache: dict | None = None


@dataclass
class Reply:
    text: str
    tokens_in: int
    tokens_out: int
    ms: float


def _load() -> dict:
    global _cache
    if _cache is None:
        _cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    return _cache


def chat(prompt: str, model: str = "", temperature: float = 0.0, max_tokens: int | None = None,
         json_mode: bool = False, sample: int = 0) -> Reply:
    """sample > 0 keeps several replies to the same prompt apart (votes at temperature > 0)."""
    model = model or settings.llm_model
    parts = [model, temperature, max_tokens, prompt] + ["json"] * json_mode + [f"sample {sample}"] * bool(sample)
    key = hashlib.sha1(json.dumps(parts).encode()).hexdigest()
    cache = _load()
    if key in cache:
        CACHED_MS["ms"] += cache[key]["ms"]
        return Reply(**cache[key])
    start = time.perf_counter()
    extra = {"response_format": {"type": "json_object"}} if json_mode else {}
    resp = traced_openai().chat.completions.create(model=model, temperature=temperature, max_tokens=max_tokens,
                                                   messages=[{"role": "user", "content": prompt}], **extra)
    reply = Reply(resp.choices[0].message.content.strip(), resp.usage.prompt_tokens, resp.usage.completion_tokens,
                  (time.perf_counter() - start) * 1000)
    cache[key] = reply.__dict__
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False))
    return reply
