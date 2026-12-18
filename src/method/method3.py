"""Method 3: M2 hierarchical + XBRL 2nd-stage retrieval, fused with RRF."""
from typing import Any, Callable, List, Optional

import numpy as np

from .base import retrieve
from .method2 import retrieve_method2_hier


def _rrf_fusion(
    list_a: List[dict],
    list_b: List[dict],
    k: int = 60,
    score_key_a: str = "score_dense",
    score_key_b: str = "score_dense",
) -> List[dict]:
    """Fuse two ranked lists by Reciprocal Rank Fusion. Each item must have 'chunk_id'."""
    chunk_to_item = {}
    chunk_to_rrf = {}

    for rank, c in enumerate(list_a):
        chunk_id = c.get("chunk_id") or f"a_{rank}"
        chunk_to_item[chunk_id] = dict(c)
        chunk_to_rrf[chunk_id] = chunk_to_rrf.get(chunk_id, 0.0) + 1.0 / (k + rank)

    for rank, c in enumerate(list_b):
        chunk_id = c.get("chunk_id") or f"b_{rank}"
        if chunk_id not in chunk_to_item:
            chunk_to_item[chunk_id] = dict(c)
        chunk_to_rrf[chunk_id] = chunk_to_rrf.get(chunk_id, 0.0) + 1.0 / (k + rank)

    fused = []
    for chunk_id, rrf_score in chunk_to_rrf.items():
        item = chunk_to_item[chunk_id]
        item["score_rrf"] = rrf_score
        fused.append(item)
    fused.sort(key=lambda x: x["score_rrf"], reverse=True)
    return fused


def retrieve_method3(
    query: str,
    *,
    embedder: Any,
    reranker: Any,
    corpus_summ_kp: List[dict],
    index_summ_kp: Any,
    resolve_target_corpus: Callable,
    corpus_xbrl: List[dict],
    index_xbrl: Any,
    top_summ_chunks: int = 100,
    use_rerank_stage1: bool = False,
    rerank_topn_stage1: int = 50,
    top_docs: int = 60,
    target_corpus_name: str = "contents_allowed",
    top_xbrl: int = 50,
    rrf_k: int = 60,
    topk: int = 10,
    use_rerank_stage2: bool = False,
    rerank_topn_stage2: int = 50,
    fallback_to_global: bool = True,
    q_emb_vec: Optional[np.ndarray] = None,
    stage_info: Optional[dict] = None,
) -> List[dict]:
    """
    Method 3: Same as M2 stage1 + stage2 (target corpus), plus retrieval over XBRL corpus;
    fuse M2 and XBRL ranked lists with RRF, then return topk.
    """
    m2_sinfo = {} if stage_info is not None else None
    list_m2 = retrieve_method2_hier(
        query,
        embedder=embedder,
        reranker=reranker,
        corpus_summ_kp=corpus_summ_kp,
        index_summ_kp=index_summ_kp,
        resolve_target_corpus=resolve_target_corpus,
        top_summ_chunks=top_summ_chunks,
        use_rerank_stage1=use_rerank_stage1,
        rerank_topn_stage1=rerank_topn_stage1,
        top_docs=top_docs,
        target_corpus_name=target_corpus_name,
        topk=max(topk, top_xbrl, rerank_topn_stage2),
        use_rerank_stage2=use_rerank_stage2,
        rerank_topn_stage2=rerank_topn_stage2,
        fallback_to_global=fallback_to_global,
        q_emb_vec=q_emb_vec,
        stage_info=m2_sinfo,
    )

    if stage_info is not None:
        if m2_sinfo:
            stage_info.update(m2_sinfo)
        stage_info["m2_doc_ids"] = [c.get("doc_id", "") for c in list_m2]

    if not corpus_xbrl or index_xbrl is None:
        return list_m2[:topk]

    list_xbrl = retrieve(
        query,
        corpus_rows=corpus_xbrl,
        faiss_index=index_xbrl,
        embedder=embedder,
        reranker=reranker,
        topk=top_xbrl,
        use_rerank=False,
        q_emb_vec=q_emb_vec.reshape(1, -1) if q_emb_vec is not None else None,
    )

    if stage_info is not None:
        stage_info["xbrl_doc_ids"] = [c.get("doc_id", "") for c in list_xbrl]

    score_key_a = "score_rerank" if use_rerank_stage2 else "score_dense"
    fused = _rrf_fusion(list_m2, list_xbrl, k=rrf_k, score_key_a=score_key_a, score_key_b="score_dense")
    return fused[:topk]
