"""Base retrieval: dense search + optional rerank."""
from typing import Any, List, Optional

import numpy as np



def retrieve(
    query: str,
    corpus_rows: List[dict],
    faiss_index: Any,
    embedder: Any,
    reranker: Any,
    topk: int = 5,
    use_rerank: bool = False,
    rerank_topn: int = 50,
    q_emb_vec: Optional[np.ndarray] = None,
) -> List[dict]:
    if q_emb_vec is not None:
        q_emb = q_emb_vec.reshape(1, -1).astype(np.float32)
    else:
        q_emb = embedder.encode([query]).astype(np.float32)
    k = int(topk * 3) if use_rerank else int(topk)
    D, I = faiss_index.search(q_emb, k)
    idxs = I[0].tolist()
    scores = D[0].tolist()
    cands = []
    for i, sc in zip(idxs, scores):
        if i < 0 or i >= len(corpus_rows):
            continue
        r = corpus_rows[int(i)]
        cands.append({
            "doc_id": r.get("doc_id"),
            "chunk_id": r.get("chunk_id"),
            "text": r.get("text"),
            "meta": r,
            "score_dense": float(sc),
        })
    if use_rerank and cands:
        cands = apply_rerank(query, cands, reranker)[:topk]
    else:
        cands = cands[:topk]
    return cands


def apply_rerank(query: str, cands: List[dict], reranker: Any) -> List[dict]:
    if not cands:
        return []
    docs = [c["text"] for c in cands]
    rs = reranker.score_pairs(query, docs, batch_size=16).tolist()
    out = []
    for c, s in zip(cands, rs):
        cc = dict(c)
        cc["score_rerank"] = float(s)
        out.append(cc)
    out.sort(key=lambda x: x["score_rerank"], reverse=True)
    for j, c in enumerate(out):
        c["rank_final"] = j
    return out
