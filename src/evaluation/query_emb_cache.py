"""On-disk cache of query embeddings (skips encoding when the same run_id is rerun)."""
import json
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from .. import config
from ..result.run_id import result_dir, run_id_from_config


def _meta_path(rid: str) -> Path:
    return result_dir(rid) / "query_embeddings_meta.json"


def _npz_path(rid: str) -> Path:
    return result_dir(rid) / "query_embeddings.npz"


def try_load_query_embeddings(
    run_id: Optional[str],
    it: List[dict],
    qid_fn: Callable[[dict], str],
) -> Optional[np.ndarray]:
    """Return an (n, dim) float32 array if the qid order and embedding settings match, else None."""
    rid = run_id or run_id_from_config()
    npz_p = _npz_path(rid)
    meta_p = _meta_path(rid)
    if not npz_p.exists() or not meta_p.exists():
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if meta.get("embed_model") != str(config.EMBED_MODEL_NAME_OR_PATH):
        return None
    if int(meta.get("query_max_length", -1)) != int(config.QUERY_MAX_LENGTH):
        return None
    want = [qid_fn(q) for q in it]
    if meta.get("n") != len(want):
        return None
    npz = np.load(npz_p, allow_pickle=True)
    got = list(npz["qids"])
    if got != want:
        return None
    emb = np.asarray(npz["embeddings"], dtype=np.float32)
    if emb.shape[0] != len(want):
        return None
    print(f"[query_emb] loaded from disk: {npz_p.name} (n={len(want)}, dim={emb.shape[1]})")
    return emb


def save_query_embeddings(
    run_id: Optional[str],
    it: List[dict],
    embs: np.ndarray,
    qid_fn: Callable[[dict], str],
) -> Optional[Path]:
    """Save query embeddings to results/<run_id>/."""
    if not getattr(config, "QUERY_EMBED_DISK_CACHE", True):
        return None
    rid = run_id or run_id_from_config()
    d = result_dir(rid)
    d.mkdir(parents=True, exist_ok=True)
    qids = [qid_fn(q) for q in it]
    embs = np.asarray(embs, dtype=np.float32)
    npz_p = _npz_path(rid)
    np.savez_compressed(npz_p, embeddings=embs, qids=np.array(qids, dtype=object))
    meta = {
        "embed_model": str(config.EMBED_MODEL_NAME_OR_PATH),
        "query_max_length": int(config.QUERY_MAX_LENGTH),
        "n": len(qids),
    }
    _meta_path(rid).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[query_emb] saved: {npz_p.name} (n={len(qids)})")
    return npz_p
