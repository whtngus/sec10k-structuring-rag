"""Gemini API embedder (based on the google-genai SDK).

Exposes the same interface as `HFEmbedder` (`encode(texts, batch_size, max_length, show_pbar)`
and the `model_name` / `model_max_length` attributes), so it can be used as a drop-in
replacement in `runner.py` / `build_or_load_embeddings`.

Official example (simplified):
    from google import genai
    from google.genai import types

    client = genai.Client()
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=["What is the meaning of life?", "How do I bake a cake?"],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768,
        ),
    )
    vecs = [e.values for e in result.embeddings]
"""
from __future__ import annotations

import math
import os
import time
from typing import List, Optional

import numpy as np
from tqdm.auto import tqdm

# Import config first so that GEMINI_API_KEY is injected into os.environ
from .. import config  # noqa: F401  (side effect: env vars)
from ..utils import normalize_l2

from google import genai
from google.genai import types


_GEMINI_PREFIXES = ("gemini-", "models/gemini-", "text-embedding-", "models/text-embedding-")


def is_gemini_model(name: str) -> bool:
    if not name:
        return False
    n = name.strip().lower()
    return any(n.startswith(p) for p in _GEMINI_PREFIXES)


def _strip_models_prefix(name: str) -> str:
    return name[len("models/"):] if name.startswith("models/") else name


class GeminiEmbedder:
    """Gemini Embedding API client. Drop-in for HFEmbedder.encode()."""

    def __init__(
        self,
        model_name_or_path: str,
        api_key: Optional[str] = None,
        task_type: Optional[str] = None,
        output_dim: Optional[int] = None,
    ):
        self.model_name = model_name_or_path
        # config injects GEMINI_API_KEY into os.environ at import time.
        # Precedence: explicit argument > config value > environment.
        self.api_key = (
            api_key
            or getattr(config, "GEMINI_API_KEY", "")
            or os.environ.get("GEMINI_API_KEY", "")
            or os.environ.get("GOOGLE_API_KEY", "")
        )
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. "
                "Set config.GEMINI_API_KEY or the GEMINI_API_KEY/GOOGLE_API_KEY environment variable."
            )

        self.task_type = task_type or getattr(
            config, "GEMINI_EMBED_TASK_TYPE_DOC", "RETRIEVAL_DOCUMENT"
        )
        self.output_dim = (
            output_dim
            if output_dim is not None
            else getattr(config, "GEMINI_EMBED_OUTPUT_DIM", None)
        )
        self.use_amp = False

        self.client = genai.Client(api_key=self.api_key)

    def _config(self) -> Optional[types.EmbedContentConfig]:
        kwargs = {}
        if self.task_type:
            kwargs["task_type"] = self.task_type
        if self.output_dim:
            kwargs["output_dimensionality"] = int(self.output_dim)
        return types.EmbedContentConfig(**kwargs) if kwargs else None

    def _embed_batch(self, batch: List[str]) -> np.ndarray:
        max_retries = int(getattr(config, "GEMINI_EMBED_MAX_RETRIES", 6))
        cfg = self._config()
        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                kwargs = {
                    "model": _strip_models_prefix(self.model_name),
                    "contents": batch,
                }
                if cfg is not None:
                    kwargs["config"] = cfg
                result = self.client.models.embed_content(**kwargs)
                embs = getattr(result, "embeddings", None) or []
                if len(embs) != len(batch):
                    raise RuntimeError(
                        f"[gemini] number of returned embeddings ({len(embs)}) != number requested ({len(batch)})"
                    )
                return np.asarray([e.values for e in embs], dtype=np.float32)
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                transient = any(
                    k in msg for k in (
                        "rate", "quota", "deadline", "unavailable",
                        "503", "429", "timeout", "temporarily",
                    )
                )
                if transient and attempt < max_retries - 1:
                    sleep_s = min(2 ** attempt, 30) + 0.1 * attempt
                    time.sleep(sleep_s)
                    continue
                raise
        raise RuntimeError(f"[gemini] retry exhausted: {last_err!r}")

    def encode(
        self,
        texts: List[str],
        batch_size: int = 100,
        max_length: int = 2048,
        show_pbar: bool = True,
    ) -> np.ndarray:
        if not texts:
            dim = int(self.output_dim or 3072)
            return np.empty((0, dim), dtype=np.float32)
        bs = int(batch_size or getattr(config, "GEMINI_EMBED_BATCH_SIZE", 100))
        bs = max(1, min(bs, 100))  # API recommended limit

        total = len(texts)
        out_vecs: List[np.ndarray] = []
        rng = range(0, total, bs)
        it = tqdm(rng, desc=f"Gemini embedding (bs={bs})", leave=True) if show_pbar else rng
        for i in it:
            arr = self._embed_batch(texts[i : i + bs])
            out_vecs.append(arr)
        vecs = np.vstack(out_vecs)
        return normalize_l2(vecs)


# ---- Cost estimation utilities -------------------------------------------

def _approx_tokens_from_chars(n_chars: int, chars_per_token: float = 4.0) -> int:
    """Approximate token count from character count (not the Gemini tokenizer); ~4 chars/token for English."""
    if n_chars <= 0:
        return 0
    return int(math.ceil(n_chars / max(0.5, chars_per_token)))


def estimate_gemini_cost(
    rows_by_corpus: dict,
    *,
    chars_per_token: float = 4.0,
    cap_tokens_per_text: int = 2048,
    usd_per_1m_tokens: Optional[float] = None,
) -> dict:
    """Estimate input tokens and USD cost from a corpus dict ({"name": [{"text": "..."}, ...]})."""
    price = (
        float(usd_per_1m_tokens)
        if usd_per_1m_tokens is not None
        else float(getattr(config, "GEMINI_EMBED_USD_PER_1M_TOKENS", 0.15))
    )
    summary = {"total_texts": 0, "total_tokens": 0, "total_usd": 0.0, "by_corpus": {}}
    for name, rows in rows_by_corpus.items():
        n_text = len(rows)
        n_tok = 0
        n_chars = 0
        for r in rows:
            t = r.get("text", "") if isinstance(r, dict) else str(r)
            chars = len(t or "")
            n_chars += chars
            tok = _approx_tokens_from_chars(chars, chars_per_token)
            if tok > cap_tokens_per_text:
                tok = cap_tokens_per_text
            n_tok += tok
        usd = n_tok * price / 1_000_000.0
        summary["by_corpus"][name] = {
            "n_texts": n_text,
            "n_chars": n_chars,
            "n_tokens": n_tok,
            "usd": usd,
        }
        summary["total_texts"] += n_text
        summary["total_tokens"] += n_tok
        summary["total_usd"] += usd
    summary["price_per_1m_tokens"] = price
    summary["chars_per_token_assumed"] = chars_per_token
    summary["cap_tokens_per_text"] = cap_tokens_per_text
    return summary


def print_cost_table(s: dict) -> None:
    print(
        f"\n[gemini cost estimate]  price=${s['price_per_1m_tokens']}/1M tokens, "
        f"~{s['chars_per_token_assumed']:.1f} chars/token, cap={s['cap_tokens_per_text']} tok/text"
    )
    print(f"{'corpus':<20} {'texts':>10} {'chars':>14} {'tokens':>14} {'USD':>10}")
    for name, c in s["by_corpus"].items():
        print(f"{name:<20} {c['n_texts']:>10,} {c['n_chars']:>14,} {c['n_tokens']:>14,} {c['usd']:>10.2f}")
    print(f"{'TOTAL':<20} {s['total_texts']:>10,} {'-':>14} {s['total_tokens']:>14,} {s['total_usd']:>10.2f}")
