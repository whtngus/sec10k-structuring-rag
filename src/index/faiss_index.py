"""FAISS index build/load (block-wise for OOM safety)."""
import json

import faiss
import numpy as np
from tqdm.auto import tqdm

from .. import config
from ..utils import sha1_str


def build_or_load_faiss_index_block(
    corpus_name: str,
    embs: np.ndarray,
    *,
    block_size: int = 200_000,
) -> faiss.Index:
    # Use the same meaningful settings as the embedding cache key; (n, d) alone would wrongly reuse the index when only e.g. max_length changes
    cfg = {
        "corpus": corpus_name,
        "embed_model": config.EMBED_MODEL_NAME_OR_PATH,
        "chunk_limit": config.CHUNK_CHAR_LIMIT,
        "chunk_overlap": config.CHUNK_CHAR_OVERLAP,
        "embed_max_length": int(config.EMBED_MAX_LENGTH),
        "n": int(embs.shape[0]),
        "d": int(embs.shape[1]),
        "block_size": int(block_size),
        "batch_mode": bool(config.RAG_BATCH_MODE),
        "batch_limit": int(config.BATCH_ACCESSION_LIMIT) if config.RAG_BATCH_MODE else None,
        "batch_seed": int(config.BATCH_ACCESSION_SEED) if config.RAG_BATCH_MODE else None,
        "batch_max_chunks_per_filing": (
            int(config.BATCH_MAX_CHUNKS_PER_FILING) if config.BATCH_MAX_CHUNKS_PER_FILING is not None else None
        ),
    }
    key = sha1_str(json.dumps(cfg, sort_keys=True))
    idx_path = config.CACHE_DIR / f"faiss_{corpus_name}_{key}.index"
    if idx_path.exists():
        index = faiss.read_index(str(idx_path))
        print(f"[cache] loaded faiss index {corpus_name}: ntotal={index.ntotal} -> {idx_path.name}")
        return index
    d = int(embs.shape[1])
    index = faiss.IndexFlatIP(d)
    n = int(embs.shape[0])
    for st in tqdm(range(0, n, block_size), desc=f"faiss.add blocks: {corpus_name}"):
        ed = min(n, st + block_size)
        block = np.asarray(embs[st:ed], dtype=np.float32)
        index.add(block)
    faiss.write_index(index, str(idx_path))
    print(f"[cache] saved faiss index {corpus_name}: ntotal={index.ntotal} -> {idx_path.name}")
    return index
