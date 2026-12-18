"""Method 5: doc-known retrieval (search only within target doc).

Assumption:
- We already "know" the correct/target document id(s) for the query
  (e.g., from QA's relevant_doc_ids).

Flow:
1) Build subset indices for the given doc_id list
2) Dense search by dot-product within the subset only
3) Optional rerank on the subset candidates
"""

from typing import Any, Callable, List, Optional

import numpy as np

from .base import apply_rerank


def retrieve_method_5(
    query: str,
    *,
    target_doc_ids: List[str],
    embedder: Any,
    reranker: Any,
    resolve_target_corpus: Callable,
    target_corpus_name: str = "contents_allowed",
    topk: int = 10,
    use_rerank: bool = False,
    rerank_topn: int = 50,
    q_emb_vec: Optional[np.ndarray] = None,
) -> List[dict]:
    """Retrieve only within the provided target_doc_ids."""
    if q_emb_vec is not None:
        q_emb_1d = q_emb_vec.reshape(-1).astype(np.float32)
        q_emb_2d = q_emb_vec.reshape(1, -1).astype(np.float32)
    else:
        q_emb_2d = embedder.encode([query]).astype(np.float32)
        q_emb_1d = q_emb_2d.reshape(-1)

    rows, embs, _idx_full, doc2idx = resolve_target_corpus(target_corpus_name)

    subset_indices = []
    for did in target_doc_ids or []:
        if not did:
            continue
        subset_indices.extend(doc2idx.get(did, []))

    if not subset_indices:
        return []

    subset_indices = np.asarray(subset_indices, dtype=np.int64)
    mat = np.asarray(embs[subset_indices], dtype=np.float32)
    scores = mat @ q_emb_1d

    n_candidates = max(topk, rerank_topn) if use_rerank else topk
    n_candidates = min(int(n_candidates), int(len(scores)))
    order = np.argsort(-scores)[:n_candidates]

    top_indices = subset_indices[order]
    top_scores = scores[order]

    cands = []
    for rank, (i, sc) in enumerate(zip(top_indices, top_scores)):
        r = rows[int(i)]
        cands.append(
            {
                "doc_id": r.get("doc_id"),
                "chunk_id": r.get("chunk_id"),
                "text": r.get("text"),
                "meta": r,
                "score_dense": float(sc),
            }
        )

    if use_rerank and cands:
        cands = apply_rerank(query, cands, reranker)
    return cands[:topk]

