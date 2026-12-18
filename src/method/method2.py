"""Method 2: hierarchical (summaries -> docs -> target corpus chunks)."""
from typing import Any, Callable, List, Optional

import numpy as np

from .base import apply_rerank, retrieve


def _dedup_docs_by_company_year(sorted_docs: list, corpus_summ_kp: List[dict], top_docs: int) -> list:
    """Deduplicate by (company, year): drop a document if one with the same (company, year) is already ranked higher."""
    doc_meta = {}
    for row in corpus_summ_kp:
        did = row.get("doc_id", "")
        if did and did not in doc_meta:
            doc_meta[did] = (row.get("company", ""), row.get("year", ""))
    seen = set()
    deduped = []
    for did, score in sorted_docs:
        key = doc_meta.get(did, (did, ""))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(did)
        if len(deduped) >= top_docs:
            break
    return deduped


def retrieve_method2_hier(
    query: str,
    *,
    embedder: Any,
    reranker: Any,
    corpus_summ_kp: List[dict],
    index_summ_kp: Any,
    resolve_target_corpus: Callable,
    top_summ_chunks: int = 20,
    use_rerank_stage1: bool = False,
    rerank_topn_stage1: int = 50,
    top_docs: int = 5,
    target_corpus_name: str = "contents_allowed",
    topk: int = 10,
    use_rerank_stage2: bool = False,
    rerank_topn_stage2: int = 50,
    fallback_to_global: bool = True,
    q_emb_vec: Optional[np.ndarray] = None,
    stage_info: Optional[dict] = None,
    dedup_company_year: bool = True,
) -> List[dict]:
    """Method 2: hierarchical (summaries -> docs -> target corpus chunks)."""
    if q_emb_vec is not None:
        q_emb_1d = q_emb_vec.reshape(-1).astype(np.float32)
        q_emb_2d = q_emb_vec.reshape(1, -1).astype(np.float32)
    else:
        q_emb_2d = embedder.encode([query]).astype(np.float32)
        q_emb_1d = q_emb_2d.reshape(-1)
    s1 = retrieve(
        query,
        corpus_rows=corpus_summ_kp,
        faiss_index=index_summ_kp,
        embedder=embedder,
        reranker=reranker,
        topk=int(top_summ_chunks * 3),
        use_rerank=use_rerank_stage1,
        rerank_topn=rerank_topn_stage1,
        q_emb_vec=q_emb_2d,
    )
    doc_score = {}
    for c in s1:
        did = c["doc_id"]
        sc = c.get("score_rerank" if use_rerank_stage1 else "score_dense", 0.0)
        doc_score[did] = max(doc_score.get(did, -999.0), sc)
    sorted_docs = sorted(doc_score.items(), key=lambda x: x[1], reverse=True)
    if dedup_company_year:
        doc_candidates = _dedup_docs_by_company_year(sorted_docs, corpus_summ_kp, top_docs)
    else:
        doc_candidates = [d for d, s in sorted_docs[:top_docs]]
    if stage_info is not None:
        stage_info["s1_doc_candidates"] = list(doc_candidates)
        stage_info["s1_n_chunks"] = len(s1)
    rows, embs, idx_full, doc2idx = resolve_target_corpus(target_corpus_name)
    subset_indices = []
    for d in doc_candidates:
        subset_indices.extend(doc2idx.get(d, []))
    if not subset_indices:
        if not fallback_to_global:
            return []
        return retrieve(
            query,
            corpus_rows=rows,
            faiss_index=idx_full,
            embedder=embedder,
            reranker=reranker,
            topk=topk,
            use_rerank=use_rerank_stage2,
            rerank_topn=rerank_topn_stage2,
            q_emb_vec=q_emb_2d,
        )
    subset_indices = np.asarray(subset_indices, dtype=np.int64)
    mat = np.asarray(embs[subset_indices], dtype=np.float32)
    scores = mat @ q_emb_1d
    n_candidates = max(topk, rerank_topn_stage2) if use_rerank_stage2 else topk
    n_candidates = min(n_candidates, len(scores))
    order = np.argsort(-scores)[:n_candidates]
    top_indices = subset_indices[order]
    top_scores = scores[order]
    cands = []
    for rank, (i, sc) in enumerate(zip(top_indices, top_scores)):
        r = rows[int(i)]
        cands.append({
            "doc_id": r.get("doc_id"),
            "chunk_id": r.get("chunk_id"),
            "text": r.get("text"),
            "meta": r,
            "score_dense": float(sc),
        })
    if use_rerank_stage2 and cands:
        cands = apply_rerank(query, cands, reranker)
    return cands[:topk]
