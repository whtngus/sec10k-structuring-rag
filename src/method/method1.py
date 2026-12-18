"""Method 1: dense top-N (no rerank)."""
from typing import Any, List, Optional

import faiss
import numpy as np


def retrieve_dense_topn(
    query: str,
    *,
    corpus_rows: List[dict],
    faiss_index: Any,
    embedder: Any,
    topN: int,
    q_emb_vec: Optional[np.ndarray] = None,
) -> List[dict]:
    """Method 1: dense top-N only (no rerank)."""
    if q_emb_vec is not None:
        q_emb = q_emb_vec.reshape(1, -1).astype(np.float32)
    else:
        q_emb = embedder.encode([query]).astype(np.float32)
    D, I = faiss_index.search(q_emb, int(topN))
    idxs = I[0].tolist()
    scores = D[0].tolist()
    cands = []
    for rank, (i, sc) in enumerate(zip(idxs, scores)):
        if i < 0:
            continue
        r = corpus_rows[int(i)]
        cands.append({
            "rank_dense": rank,
            "score_dense": float(sc),
            "chunk_id": r.get("chunk_id", ""),
            "doc_id": r.get("doc_id", ""),
            "text": r.get("text", ""),
            "meta": r,
        })
    return cands
