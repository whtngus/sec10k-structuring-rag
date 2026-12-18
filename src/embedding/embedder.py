"""HFEmbedder + build_or_load_embeddings with cache."""
import os

# Keep transformers from registering a TensorFlow backend (and raising ValueError when TF is missing or broken); only PyTorch is used
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

import json
from typing import Dict, List, Tuple

import numpy as np
from tqdm.auto import tqdm

from .. import config
from ..utils import normalize_l2, read_json, sha1_str, write_json, write_np


class HFEmbedder:
    def __init__(self, model_name_or_path: str, device: str = None, use_amp: bool = True):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.model_name = model_name_or_path
        self.device = device or config.DEVICE
        self.use_amp = use_amp and (str(self.device).startswith("cuda"))
        if str(self.device).startswith("cuda"):
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass
        # jina-embeddings-v2 needs its own model code (JinaBertModel, ALiBi). Without trust_remote_code it is
        # loaded as a plain BertModel and the mismatched weights are randomly initialised on every load.
        trc = "jina" in str(model_name_or_path).lower()
        self.tok = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True, trust_remote_code=trc)
        self.enc = AutoModel.from_pretrained(model_name_or_path, trust_remote_code=trc)
        if trc and type(self.enc).__name__ != "JinaBertModel":
            raise RuntimeError(f"jina model loaded as {type(self.enc).__name__}; expected JinaBertModel")
        self.enc.eval()
        self.enc.to(self.device)
        cfg_max = getattr(self.enc.config, "max_position_embeddings", None)
        tok_max = getattr(self.tok, "model_max_length", None)
        cands = [x for x in (cfg_max, tok_max) if isinstance(x, int) and 0 < x < 10**9]
        self.model_max_length = min(cands) if cands else 1024

    def encode(
        self,
        texts: List[str],
        batch_size: int = 16,
        max_length: int = 1024,
        show_pbar: bool = True,
    ) -> np.ndarray:
        import torch
        if not texts:
            return np.empty((0, self.enc.config.hidden_size), dtype=np.float32)
        ml = min(int(max_length), int(self.model_max_length or max_length))
        vecs = []
        rng = range(0, len(texts), batch_size)
        it = tqdm(rng, desc=f"Embedding (bs={batch_size}, max_len={ml})", leave=True) if show_pbar else rng
        for i in it:
            batch = texts[i : i + batch_size]
            inp = self.tok(
                batch,
                padding=True,
                truncation=True,
                max_length=ml,
                return_tensors="pt",
                pad_to_multiple_of=8 if str(self.device).startswith("cuda") else None,
            )
            inp = {k: v.to(self.device) for k, v in inp.items()}
            with torch.inference_mode():  # no gradients (otherwise long batches run out of GPU memory)
                if self.use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        out = self.enc(**inp)
                else:
                    out = self.enc(**inp)
            last = out.last_hidden_state
            attn = inp["attention_mask"].unsqueeze(-1)
            masked = last * attn
            denom = attn.sum(dim=1).clamp(min=1)
            emb = (masked.sum(dim=1) / denom).detach().float().cpu().numpy()
            vecs.append(emb)
        vecs = np.vstack(vecs)
        return normalize_l2(vecs)


def build_or_load_embeddings(
    corpus_name: str,
    rows: List[dict],
    embedder,
) -> Tuple[np.ndarray, List[str], Dict[str, int]]:
    # The Gemini API embedder uses its own batchEmbedContents limit (<=100)
    is_api = embedder.__class__.__name__ == "GeminiEmbedder"
    if is_api:
        batch_size = int(getattr(config, "GEMINI_EMBED_BATCH_SIZE", 100))
    else:
        batch_size = (
            int(config.EMBED_BATCH_SIZE_SUMMARIES_KP)
            if corpus_name == "summaries_kp"
            else int(config.EMBED_BATCH_SIZE)
        )
    cfg = {
        "corpus": corpus_name,
        "embed_model": embedder.model_name,
        "n_rows": len(rows),
        "chunk_limit": config.CHUNK_CHAR_LIMIT,
        "chunk_overlap": config.CHUNK_CHAR_OVERLAP,
        "max_length": int(config.EMBED_MAX_LENGTH),
        "batch_size": batch_size,
        "batch_mode": bool(config.RAG_BATCH_MODE),
        "batch_limit": int(config.BATCH_ACCESSION_LIMIT) if config.RAG_BATCH_MODE else None,
        "batch_seed": int(config.BATCH_ACCESSION_SEED) if config.RAG_BATCH_MODE else None,
        "batch_max_chunks_per_filing": (
            int(config.BATCH_MAX_CHUNKS_PER_FILING) if config.BATCH_MAX_CHUNKS_PER_FILING is not None else None
        ),
        "summaries_kp_add_company_year": corpus_name == "summaries_kp",
    }
    if is_api:
        cfg["api_provider"] = "gemini"
        cfg["api_output_dim"] = getattr(embedder, "output_dim", None)
        cfg["api_task_type"] = getattr(embedder, "task_type", None)
    key = sha1_str(json.dumps(cfg, sort_keys=True))
    emb_path = config.CACHE_DIR / f"emb_{corpus_name}_{key}.npy"
    ids_path = config.CACHE_DIR / f"emb_{corpus_name}_{key}.chunk_ids.json"
    if emb_path.exists() and ids_path.exists():
        embs = np.load(emb_path, mmap_mode="r")
        chunk_ids = read_json(ids_path)
        id2i = {cid: i for i, cid in enumerate(chunk_ids)}
        print(f"[cache] loaded embeddings(mmap) {corpus_name}: embs={embs.shape} -> {emb_path.name}")
        return embs, chunk_ids, id2i
    texts = [r.get("text", "") for r in rows]
    chunk_ids = [r["chunk_id"] for r in rows]
    embs = embedder.encode(texts, batch_size=cfg["batch_size"], max_length=cfg["max_length"], show_pbar=True)
    write_np(emb_path, embs.astype(np.float32))
    write_json(ids_path, chunk_ids)
    id2i = {cid: i for i, cid in enumerate(chunk_ids)}
    print(f"[cache] saved embeddings {corpus_name}: embs={embs.shape} -> {emb_path.name}")
    return embs, chunk_ids, id2i
