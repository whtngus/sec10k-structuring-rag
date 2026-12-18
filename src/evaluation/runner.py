"""Full evaluation runner: build resources, run method1/2/3/4, save or load result."""
import time
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from tqdm.auto import tqdm

from .. import config
from ..corpus import build_or_load_corpus
from ..embedding import HFEmbedder, build_or_load_embeddings, make_embedder, is_gemini_model
from ..index import build_or_load_faiss_index_block, build_docid_to_indices
from ..method import (
    apply_rerank,
    retrieve_dense_topn,
    retrieve_method2_hier,
    retrieve_method3,
    retrieve_method4,
    retrieve_method_5,
)
from ..result import (
    run_id_from_config,
    save_result,
    try_load_result,
    load_eval_checkpoint_manifest,
    save_eval_checkpoint_manifest,
)
from ..reranker import CrossEncoderReranker

from .qa import load_pass_v2_sampled
from .metrics import (
    eval_metrics_for_slice,
    eval_metrics_expanded,
    eval_metrics_expanded_batch,
    eval_expansion_full,
    build_expansion_index,
    qid_of,
    _get_relevant_doc_ids,
    _doc_hit_strict,
)


def _topk_doc_ids_to_set(t) -> set:
    if t is None or (isinstance(t, float) and pd.isna(t)):
        return set()
    if isinstance(t, (list, tuple)):
        return set(t)
    if hasattr(t, "tolist"):
        try:
            return set(t.tolist())
        except Exception:
            return set()
    return {t} if t else set()


def _backfill_doc_hit_strict_column(df: pd.DataFrame) -> pd.DataFrame:
    """Fill doc_hit_strict for cached records that lack it, from top_k_doc_ids + QA relevant_doc_ids."""
    if df.empty or "doc_hit_strict" in df.columns:
        return df
    if "top_k_doc_ids" not in df.columns or "qid" not in df.columns:
        return df
    qa_rows, _ = load_pass_v2_sampled(config.QA_DIR, config.SAMPLE_PER_LEVEL)
    it = qa_rows if config.MAX_Q is None else qa_rows[: int(config.MAX_Q)]
    rel_map = {str(qid_of(q)): _get_relevant_doc_ids(q) for q in it}
    qids = df["qid"].to_numpy()
    tops = df["top_k_doc_ids"].to_numpy()
    n = len(df)
    out = [0.0] * n
    for i in range(n):
        rel = rel_map.get(str(qids[i]), set())
        if not rel:
            continue
        dhs = _doc_hit_strict(rel, list(_topk_doc_ids_to_set(tops[i])))
        out[i] = float(dhs)
    df = df.copy()
    df["doc_hit_strict"] = out
    return df


def _ensure_doc_hit_strict_on_cached_df(
    rid: str,
    records_df: pd.DataFrame,
    run_meta: Optional[dict],
    run_description: Optional[str],
) -> pd.DataFrame:
    if records_df.empty or "doc_hit_strict" in records_df.columns:
        return records_df
    if "top_k_doc_ids" not in records_df.columns or "qid" not in records_df.columns:
        return records_df
    print(
        "[cache] records lack doc_hit_strict → backfilling from QA and saving parquet"
    )
    df = _backfill_doc_hit_strict_column(records_df)
    meta = dict(run_meta) if run_meta else {}
    desc = run_description if run_description is not None else meta.get("description", "")
    save_result(
        df,
        meta,
        run_id=rid,
        run_description=str(desc).strip() or None,
        start_time=meta.get("started_at") or None,
        errors_df=None,
    )
    return df


def _encode_queries_with_disk_cache(
    embedder,
    it: list,
    rid: str,
    use_query_emb_cache: bool,
):
    """Query embeddings: load from the disk cache if present, otherwise encode and save."""
    from .query_emb_cache import try_load_query_embeddings, save_query_embeddings

    all_queries = [q["query"] for q in it]
    t0 = time.time()
    if use_query_emb_cache and getattr(config, "QUERY_EMBED_DISK_CACHE", True):
        loaded = try_load_query_embeddings(rid, it, qid_of)
        if loaded is not None:
            encode_sec = time.time() - t0
            return loaded, encode_sec
    all_query_embs = embedder.encode(
        all_queries,
        batch_size=config.QUERY_EMBED_BATCH_SIZE,
        max_length=config.QUERY_MAX_LENGTH,
        show_pbar=True,
    )
    encode_sec = time.time() - t0
    if use_query_emb_cache and getattr(config, "QUERY_EMBED_DISK_CACHE", True):
        save_query_embeddings(rid, it, all_query_embs, qid_of)
    return all_query_embs, encode_sec


def _build_errors_df(res_df: pd.DataFrame, qid_to_qa: dict) -> Optional[pd.DataFrame]:
    """Collect rows with K=ERROR_ANALYSIS_K and doc_hit_any==0 or must_include_strict_hit==0, with query, relevant_doc_ids, must_include and top_k_doc_ids."""
    err_k = getattr(config, "ERROR_ANALYSIS_K", None)
    if err_k is None or res_df.empty or "top_k_doc_ids" not in res_df.columns:
        return None
    sub = res_df[(res_df["K"] == err_k) & ((res_df["doc_hit_any"] == 0) | (res_df["must_include_strict_hit"] == 0))]
    if sub.empty:
        return None
    rows = []
    for _, r in sub.iterrows():
        qa = qid_to_qa.get(r["qid"], {})
        row_dict = {
            "qid": r["qid"],
            "corpus": r["corpus"],
            "rerank": r["rerank"],
            "K": int(r["K"]),
            "level": int(r["level"]) if pd.notna(r["level"]) else -1,
            "ctx_expansion": int(r["ctx_expansion"]) if "ctx_expansion" in r and pd.notna(r.get("ctx_expansion")) else 0,
            "query": qa.get("query", ""),
            "relevant_doc_ids": qa.get("relevant_doc_ids", []),
            "must_include": qa.get("must_include", []),
            "doc_hit_any": float(r["doc_hit_any"]),
            "must_include_strict_hit": float(r["must_include_strict_hit"]),
            "must_include_hit_ratio": float(r["must_include_hit_ratio"]),
            "top_k_doc_ids": r.get("top_k_doc_ids", []),
        }
        if "doc_hit_strict" in r.index:
            row_dict["doc_hit_strict"] = float(r["doc_hit_strict"])
        if "must_include_hits" in r:
            row_dict["must_include_hits"] = r["must_include_hits"]
        rows.append(row_dict)
    return pd.DataFrame(rows)


def _parse_stored_list(val):
    """Convert list columns loaded from parquet back to lists."""
    import ast
    import numpy as np
    if isinstance(val, list):
        return val
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, str):
        val = val.strip()
        if val.startswith("["):
            try:
                return ast.literal_eval(val)
            except Exception:
                return []
        return []
    return []


def _required_checkpoint_units() -> list:
    """List of checkpoint unit IDs (from config)."""
    units = []
    for c in config.M1_CORPUS_LIST:
        units.append(f"m1::{c}")
    for t in config.M2_CORPUS_LIST:
        for use_rr1 in [False, True]:
            for use_rr2 in [False, True]:
                rr_tag = f"s1={'rerank' if use_rr1 else 'none'}|s2={'rerank' if use_rr2 else 'none'}"
                units.append(f"m2::{t}::{rr_tag}")
    if getattr(config, "M3_CORPUS_LIST", []):
        for t in config.M3_CORPUS_LIST:
            for use_rr1 in [False, True]:
                for use_rr2 in [False, True]:
                    rr_tag = f"s1={'rerank' if use_rr1 else 'none'}|s2={'rerank' if use_rr2 else 'none'}"
                    units.append(f"m3::{t}::{rr_tag}")
    for t in getattr(config, "M4_CORPUS_LIST", []) or []:
        for use_rr in [False, True]:
            units.append(f"m4::{t}::{'rerank' if use_rr else 'none'}")
    for t in getattr(config, "M5_CORPUS_LIST", []) or []:
        for use_rr in [False, True]:
            rr_tag = "default" if use_rr else "base"
            units.append(f"m5::{t}::{rr_tag}")
    if any(s > 0 for s in getattr(config, "CONTEXT_EXPANSION_SIZES", [])):
        units.append("expansion")
    return units


def _cands_from_record_row(row) -> list:
    """Rebuild minimal candidate dicts from a records row (for context expansion)."""
    doc_ids = row.get("top_k_doc_ids", [])
    chunk_ids = row.get("top_k_chunk_ids", [])
    doc_ids = _parse_stored_list(doc_ids) if not isinstance(doc_ids, list) else doc_ids
    chunk_ids = _parse_stored_list(chunk_ids) if not isinstance(chunk_ids, list) else chunk_ids
    if len(doc_ids) != len(chunk_ids):
        n = min(len(doc_ids), len(chunk_ids))
        doc_ids, chunk_ids = doc_ids[:n], chunk_ids[:n]
    return [{"doc_id": d, "chunk_id": c, "text": ""} for d, c in zip(doc_ids, chunk_ids)]


def _hydrate_m1_caches_from_df(
    df: pd.DataFrame,
    corpus_name: str,
    K_MAX: int,
    topN: int,
    dense_cache: dict,
    rerank_cache: dict,
) -> None:
    base = df[
        (df["corpus"] == corpus_name)
        & (df.get("ctx_expansion", 0) == 0)
        & (df["K"] == K_MAX)
    ]
    for rr in ["none", "rerank"]:
        sub = base[base["rerank"] == rr]
        for _, row in sub.iterrows():
            qid = row["qid"]
            key = (corpus_name, qid, topN)
            cands = _cands_from_record_row(row)
            if rr == "none":
                dense_cache[key] = cands
            else:
                rerank_cache[key] = cands


def _hydrate_m2_cache_from_df(
    df: pd.DataFrame,
    target: str,
    use_rr1: bool,
    use_rr2: bool,
    K_MAX: int,
    m2_cache: dict,
    m2_stage_cache: dict,
) -> None:
    def _has_value(x) -> bool:
        """pd.notna can return an array for list/ndarray values, which breaks an if condition.
        Here only None/NaN/empty string count as False; everything else is True.
        """
        if x is None:
            return False
        # Handle pandas NaN (float)
        try:
            # pd.isna returns a bool only for scalars; for list/ndarray it may return an array
            is_na = pd.isna(x)
            if isinstance(is_na, bool) and is_na:
                return False
        except Exception:
            pass
        if isinstance(x, str) and not x.strip():
            return False
        return True

    rr_tag = f"s1={'rerank' if use_rr1 else 'none'}|s2={'rerank' if use_rr2 else 'none'}"
    corpus = f"method2[{target}]"
    base = df[
        (df["corpus"] == corpus)
        & (df["rerank"] == rr_tag)
        & (df.get("ctx_expansion", 0) == 0)
        & (df["K"] == K_MAX)
    ]
    for _, row in base.iterrows():
        qid = row["qid"]
        key = (
            target,
            qid,
            use_rr1,
            use_rr2,
            config.M2_TOP_SUMM_CHUNKS,
            config.M2_TOP_DOCS,
            K_MAX,
        )
        m2_cache[key] = _cands_from_record_row(row)
        if "s1_doc_candidates" in row.index and _has_value(row.get("s1_doc_candidates")):
            m2_stage_cache[key] = {"s1_doc_candidates": row.get("s1_doc_candidates", [])}
        else:
            m2_stage_cache[key] = {}


def _hydrate_m3_cache_from_df(
    df: pd.DataFrame,
    target: str,
    use_rr1: bool,
    use_rr2: bool,
    K_MAX: int,
    m3_cache: dict,
    m3_stage_cache: dict,
) -> None:
    rr_tag = f"s1={'rerank' if use_rr1 else 'none'}|s2={'rerank' if use_rr2 else 'none'}"
    corpus = f"method3[{target}]"
    base = df[
        (df["corpus"] == corpus)
        & (df["rerank"] == rr_tag)
        & (df.get("ctx_expansion", 0) == 0)
        & (df["K"] == K_MAX)
    ]
    for _, row in base.iterrows():
        qid = row["qid"]
        key = (
            target,
            qid,
            use_rr1,
            use_rr2,
            config.M2_TOP_SUMM_CHUNKS,
            config.M2_TOP_DOCS,
            config.M3_TOP_XBRL,
            config.M3_RRF_K,
            K_MAX,
        )
        m3_cache[key] = _cands_from_record_row(row)
        si = m3_stage_cache.get(key, {})
        if "s1_doc_candidates" in row.index:
            si["s1_doc_candidates"] = row.get("s1_doc_candidates", [])
        if "m2_doc_ids" in row.index:
            si["m2_doc_ids"] = row.get("m2_doc_ids", [])
        if "xbrl_doc_ids" in row.index:
            si["xbrl_doc_ids"] = row.get("xbrl_doc_ids", [])
        m3_stage_cache[key] = si


def _hydrate_m4_cache_from_df(
    df: pd.DataFrame,
    target: str,
    use_rr: bool,
    K_MAX: int,
    m4_cache: dict,
    m4_stage_cache: dict,
) -> None:
    rr_tag = "rerank" if use_rr else "none"
    corpus = f"method4[{target}]"
    base = df[
        (df["corpus"] == corpus)
        & (df["rerank"] == rr_tag)
        & (df.get("ctx_expansion", 0) == 0)
        & (df["K"] == K_MAX)
    ]
    for _, row in base.iterrows():
        qid = row["qid"]
        key = (target, qid, use_rr, config.M4_TOP_SUMM_CHUNKS, K_MAX)
        m4_cache[key] = _cands_from_record_row(row)
        m4_stage_cache[key] = {
            "llm_selected": row.get("llm_selected", []),
            "llm_candidates": row.get("llm_candidates", []),
            "llm_response": row.get("llm_response", ""),
            "llm_error": row.get("llm_error", ""),
        }


def _hydrate_m5_cache_from_df(
    df: pd.DataFrame,
    target: str,
    rr_tag: str,
    K_MAX: int,
    m5_cache: dict,
) -> None:
    corpus = f"method5[{target}]"
    base = df[
        (df["corpus"] == corpus)
        & (df["rerank"] == rr_tag)
        & (df.get("ctx_expansion", 0) == 0)
        & (df["K"] == K_MAX)
    ]
    use_rr = rr_tag == "default"
    for _, row in base.iterrows():
        qid = row["qid"]
        key = (target, qid, use_rr, K_MAX)
        m5_cache[key] = _cands_from_record_row(row)


def _hydrate_skipped_units_from_df(
    df: pd.DataFrame,
    units_done: set,
    K_MAX: int,
    topN: int,
    dense_cache: dict,
    rerank_cache: dict,
    m2_cache: dict,
    m2_stage_cache: dict,
    m3_cache: dict,
    m3_stage_cache: dict,
    m4_cache: dict,
    m4_stage_cache: dict,
    m5_cache: dict,
) -> None:
    """On resume, restore the in-memory caches for completed units (for the expansion step)."""
    for u in units_done:
        if u.startswith("m1::"):
            _hydrate_m1_caches_from_df(df, u.split("::", 1)[1], K_MAX, topN, dense_cache, rerank_cache)
        elif u.startswith("m2::"):
            try:
                _, target, rr_tag = u.split("::", 2)
            except ValueError:
                continue
            for use_rr1 in [False, True]:
                for use_rr2 in [False, True]:
                    t = f"s1={'rerank' if use_rr1 else 'none'}|s2={'rerank' if use_rr2 else 'none'}"
                    if t == rr_tag:
                        _hydrate_m2_cache_from_df(
                            df, target, use_rr1, use_rr2, K_MAX, m2_cache, m2_stage_cache
                        )
        elif u.startswith("m3::"):
            try:
                _, target, rr_tag = u.split("::", 2)
            except ValueError:
                continue
            for use_rr1 in [False, True]:
                for use_rr2 in [False, True]:
                    t = f"s1={'rerank' if use_rr1 else 'none'}|s2={'rerank' if use_rr2 else 'none'}"
                    if t == rr_tag:
                        _hydrate_m3_cache_from_df(
                            df, target, use_rr1, use_rr2, K_MAX, m3_cache, m3_stage_cache
                        )
        elif u.startswith("m4::"):
            try:
                _, target, rr = u.split("::", 2)
            except ValueError:
                continue
            use_rr = rr == "rerank"
            _hydrate_m4_cache_from_df(df, target, use_rr, K_MAX, m4_cache, m4_stage_cache)
        elif u.startswith("m5::"):
            try:
                _, target, rr_tag = u.split("::", 2)
            except ValueError:
                continue
            if rr_tag not in ("base", "default"):
                continue
            _hydrate_m5_cache_from_df(df, target, rr_tag, K_MAX, m5_cache)


def _save_eval_checkpoint(
    rid: str,
    records: list,
    units_done: list,
    started_at: str,
    run_description: Optional[str],
    qid_to_qa: dict,
    encode_sec: float,
    partial_note: str = "",
) -> None:
    """Save records.parquet + manifest when a unit completes."""
    if not getattr(config, "EVAL_CHECKPOINT", False):
        return
    req = _required_checkpoint_units()
    rdf = pd.DataFrame(records)
    run_meta = {
        "n_queries": len(qid_to_qa),
        "encode_sec": round(encode_sec, 2) if encode_sec is not None else 0,
        "methods": ["checkpoint_partial"],
        "checkpoint_units": f"{len(units_done)}/{len(req)}",
        "summary": partial_note or f"checkpoint partial: {len(units_done)} units, rows={len(rdf)}",
    }
    errors_df = _build_errors_df(rdf, qid_to_qa)
    save_result(
        rdf,
        run_meta,
        run_id=rid,
        run_description=run_description,
        start_time=started_at,
        errors_df=errors_df,
    )
    save_eval_checkpoint_manifest(rid, units_done)


def _run_expansion_only(
    records_loaded: pd.DataFrame,
    rid: str,
    run_description: Optional[str],
    use_query_emb_cache: bool = True,
) -> pd.DataFrame:
    """Compute only the context expansion metrics, using the chunk_ids of cached results."""
    started_at = datetime.now(timezone.utc).isoformat()
    t_start = time.time()

    man = load_eval_checkpoint_manifest(rid) or {}
    if man.get("rebuild_units_done"):
        print("[exp_only] rebuild checkpoint found → resuming rebuild")
        return _rebuild_with_expansion(
            records_loaded, rid, run_description, use_query_emb_cache=use_query_emb_cache
        )

    has_chunk_ids = "top_k_chunk_ids" in records_loaded.columns
    if not has_chunk_ids:
        print("[exp_only] ⚠ cache has no top_k_chunk_ids → rerunning retrieval to get chunk_ids, then computing expansion")
        return _rebuild_with_expansion(
            records_loaded, rid, run_description, use_query_emb_cache=use_query_emb_cache
        )

    # Deduplicate sizes so the same expansion is not computed twice
    CTX_EXP_SIZES = sorted({int(s) for s in getattr(config, "CONTEXT_EXPANSION_SIZES", []) if s > 0})
    if not CTX_EXP_SIZES:
        return records_loaded

    qa_rows, per_level = load_pass_v2_sampled(config.QA_DIR, config.SAMPLE_PER_LEVEL)
    it = qa_rows if config.MAX_Q is None else qa_rows[: int(config.MAX_Q)]
    qid_to_qa = {qid_of(q): q for q in it}
    K_LIST = config.K_LIST

    config.ensure_dirs()
    exp_indices = {}
    all_corpus_names = set(config.M1_CORPUS_LIST + config.M2_CORPUS_LIST + list(config.M4_CORPUS_LIST or []))
    for cname in all_corpus_names:
        corpus_rows = build_or_load_corpus(cname)
        exp_indices[cname] = build_expansion_index(corpus_rows)
    print(f"[exp_only] expansion indices built for {len(exp_indices)} corpora")

    def _resolve_base(corpus_tag):
        if "[" in corpus_tag:
            return corpus_tag.split("[")[-1].rstrip("]")
        return corpus_tag

    if "ctx_expansion" not in records_loaded.columns:
        records_loaded["ctx_expansion"] = 0
    base_df = records_loaded[records_loaded["ctx_expansion"] == 0]
    existing_exp = records_loaded[records_loaded["ctx_expansion"] > 0]
    existing_sizes = set(existing_exp["ctx_expansion"].unique()) if not existing_exp.empty else set()
    new_sizes = [s for s in CTX_EXP_SIZES if s not in existing_sizes]

    if not new_sizes:
        print("[exp_only] all expansion sizes are already cached.")
        return records_loaded

    print(f"[exp_only] expansion sizes to compute: {new_sizes}")
    new_records = []
    # Separate parts cache per base corpus (avoids caching wrong neighbouring text when chunk_ids collide)
    parts_caches_by_base: dict = {}
    for _, row in tqdm(base_df.iterrows(), desc="[exp_only]", total=len(base_df)):
        corpus_tag = row["corpus"]
        base_cname = _resolve_base(corpus_tag)
        eidx = exp_indices.get(base_cname)
        if not eidx:
            continue
        qid = row["qid"]
        q = qid_to_qa.get(qid)
        if not q:
            continue
        chunk_ids = _parse_stored_list(row.get("top_k_chunk_ids", []))
        doc_ids = _parse_stored_list(row.get("top_k_doc_ids", []))
        cands = [{"chunk_id": cid, "doc_id": did} for cid, did in zip(chunk_ids, doc_ids)]
        pc = parts_caches_by_base.setdefault(base_cname, {})
        batch = eval_metrics_expanded_batch(q, cands, new_sizes, eidx, _parts_cache=pc)
        for exp_size, m in batch.items():
            new_rec = {
                "corpus": corpus_tag, "rerank": row["rerank"],
                "K": int(row["K"]), "level": int(row["level"]),
                "qid": qid, "ctx_expansion": exp_size,
                "top_k_doc_ids": doc_ids, "top_k_chunk_ids": chunk_ids,
                **m,
            }
            new_records.append(new_rec)

    res_df = pd.concat([records_loaded, pd.DataFrame(new_records)], ignore_index=True)
    total_sec = time.time() - t_start
    print(f"[exp_only] +{len(new_records)} expansion records (total {len(res_df)} rows, {total_sec:.1f}s)")

    run_meta = {
        "n_queries": len(it),
        "total_sec": round(total_sec, 2),
        "methods": ["exp_only_merge"],
        "ctx_expansion_sizes": [0] + CTX_EXP_SIZES,
        "summary": f"exp_only merge: +{len(new_records)} rows, total={len(res_df)}",
    }
    errors_df = _build_errors_df(res_df, qid_to_qa)
    save_result(res_df, run_meta, run_id=rid,
                run_description=run_description, start_time=started_at,
                errors_df=errors_df)
    return res_df


def _fill_cand_texts(cands: list, corpus_rows: list) -> list:
    """Fill empty candidate texts by looking up chunk_id in corpus_rows (needed for reranking)."""
    if not cands or all(c.get("text") for c in cands):
        return cands
    cid_to_text = {r.get("chunk_id", ""): r.get("text", "")
                   for r in corpus_rows if r.get("chunk_id")}
    for c in cands:
        if not c.get("text"):
            c["text"] = cid_to_text.get(c.get("chunk_id", ""), "")
    return cands


def _rebuild_scope_from_base(base_df: pd.DataFrame) -> dict:
    """Scope for re-retrieval: only the (corpus, rerank) combinations present in base_df."""
    m1_list = list(getattr(config, "M1_CORPUS_LIST", []) or [])
    m1_order = {c: i for i, c in enumerate(m1_list)}
    m1_set = set(m1_list)
    m1_corpora: set = set()
    m1_needs_rerank: set = set()
    m2_keys: set = set()
    m4_keys: set = set()
    for _, row in base_df.iterrows():
        ct = str(row.get("corpus", "") or "")
        rr = str(row.get("rerank", "none") or "none")
        if ct in m1_set:
            m1_corpora.add(ct)
            if rr == "rerank":
                m1_needs_rerank.add(ct)
        elif ct.startswith("method2["):
            try:
                inner = ct.split("[", 1)[1].rsplit("]", 1)[0]
            except Exception:
                continue
            use_rr1 = "s1=rerank" in rr
            use_rr2 = "s2=rerank" in rr
            m2_keys.add((inner, use_rr1, use_rr2))
        elif ct.startswith("method4["):
            try:
                inner = ct.split("[", 1)[1].rsplit("]", 1)[0]
            except Exception:
                continue
            use_rr = rr == "rerank"
            m4_keys.add((inner, use_rr))
    return {
        "m1_corpora": sorted(m1_corpora, key=lambda c: m1_order.get(c, 999)),
        "m1_needs_rerank": m1_needs_rerank,
        "m2_keys": sorted(m2_keys),
        "m4_keys": sorted(m4_keys),
    }


def _save_rebuild_checkpoint(
    rid: str,
    base_df: pd.DataFrame,
    rebuild_done: set,
    started_at: str,
    run_description: Optional[str],
    qid_to_qa: dict,
) -> None:
    """Save a checkpoint during rebuild (base_df + manifest)."""
    run_meta = {
        "n_queries": len(qid_to_qa),
        "methods": ["rebuild_checkpoint"],
        "summary": f"rebuild checkpoint: {len(rebuild_done)} units, {len(base_df)} rows",
    }
    errors_df = _build_errors_df(base_df, qid_to_qa)
    save_result(base_df, run_meta, run_id=rid,
                run_description=run_description, start_time=started_at,
                errors_df=errors_df)
    man = load_eval_checkpoint_manifest(rid) or {}
    existing_units = man.get("units_done", [])
    save_eval_checkpoint_manifest(
        rid, existing_units,
        extra={"rebuild_units_done": sorted(rebuild_done)},
    )


def _rebuild_with_expansion(
    records_loaded: pd.DataFrame,
    rid: str,
    run_description: Optional[str],
    use_query_emb_cache: bool = True,
) -> pd.DataFrame:
    """When the cache has no chunk_ids: rerun retrieval to obtain them.
    Checkpoints per task unit (m1:dense, m1:rerank, m2, m4) allow
    resuming after an interruption."""
    started_at = datetime.now(timezone.utc).isoformat()
    t_start = time.time()

    qa_rows, per_level = load_pass_v2_sampled(config.QA_DIR, config.SAMPLE_PER_LEVEL)
    it = qa_rows if config.MAX_Q is None else qa_rows[: int(config.MAX_Q)]
    qid_to_qa = {qid_of(q): q for q in it}
    K_LIST = config.K_LIST
    K_MAX = int(max(K_LIST))

    if "ctx_expansion" not in records_loaded.columns:
        records_loaded["ctx_expansion"] = 0
    base_df = records_loaded[records_loaded["ctx_expansion"] == 0].copy()
    if "top_k_chunk_ids" not in base_df.columns:
        base_df["top_k_chunk_ids"] = [[] for _ in range(len(base_df))]

    scope = _rebuild_scope_from_base(base_df)
    print(f"[rebuild] scope: M1={scope['m1_corpora']}, "
          f"M2={len(scope['m2_keys'])} combos, M4={len(scope['m4_keys'])} combos")

    man = load_eval_checkpoint_manifest(rid) or {}
    rebuild_done = set(man.get("rebuild_units_done", []))
    if rebuild_done:
        print(f"[rebuild] resuming from checkpoint: {len(rebuild_done)} units done → "
              f"{sorted(rebuild_done)}")

    res = _build_resources()
    embedder = res["embedder"]
    reranker = res["reranker"]
    resolve_corpus = res["resolve_corpus"]
    corpus_summ_kp = res["corpus_summ_kp"]
    index_summ_kp = res["index_summ_kp"]

    all_query_embs, _enc_sec = _encode_queries_with_disk_cache(
        embedder, it, rid, use_query_emb_cache
    )
    qid2emb = {qid_of(q): emb for q, emb in zip(it, all_query_embs)}

    dense_cache: dict = {}
    rerank_cache: dict = {}
    m2_cache: dict = {}
    m4_cache: dict = {}
    cands_lookup: dict = {}
    topN = max(K_MAX, config.RERANK_TOPN)

    # ── Completed units → hydrate caches ──
    if rebuild_done:
        for corpus_name in scope["m1_corpora"]:
            if (f"rebuild:m1:dense::{corpus_name}" in rebuild_done
                    or f"rebuild:m1:rerank::{corpus_name}" in rebuild_done):
                _hydrate_m1_caches_from_df(
                    base_df, corpus_name, K_MAX, topN,
                    dense_cache, rerank_cache,
                )
                for (cn, qid, _), cands in dense_cache.items():
                    if cn == corpus_name:
                        cands_lookup[(corpus_name, "none", qid)] = cands
                for (cn, qid, _), cands in rerank_cache.items():
                    if cn == corpus_name:
                        cands_lookup[(corpus_name, "rerank", qid)] = cands
        for (target, use_rr1, use_rr2) in scope["m2_keys"]:
            rr1_tag = "rerank" if use_rr1 else "none"
            rr2_tag = "rerank" if use_rr2 else "none"
            rr_tag = f"s1={rr1_tag}|s2={rr2_tag}"
            if f"rebuild:m2::{target}::{rr_tag}" in rebuild_done:
                tag = f"method2[{target}]"
                sub = base_df[
                    (base_df["corpus"] == tag)
                    & (base_df["rerank"] == rr_tag)
                    & (base_df["K"] == K_MAX)
                ]
                for _, row in sub.iterrows():
                    cands_lookup[(tag, rr_tag, row["qid"])] = _cands_from_record_row(row)
        for (target, use_rr) in scope["m4_keys"]:
            rr_tag = "rerank" if use_rr else "none"
            if f"rebuild:m4::{target}::{rr_tag}" in rebuild_done:
                tag = f"method4[{target}]"
                sub = base_df[
                    (base_df["corpus"] == tag)
                    & (base_df["rerank"] == rr_tag)
                    & (base_df["K"] == K_MAX)
                ]
                for _, row in sub.iterrows():
                    cands_lookup[(tag, rr_tag, row["qid"])] = _cands_from_record_row(row)

    # ── M1: dense → rerank (checkpoint per corpus and stage) ──
    for corpus_name in scope["m1_corpora"]:
        rows_corp, _embs, idx_corp = resolve_corpus(corpus_name)[:3]

        unit_dense = f"rebuild:m1:dense::{corpus_name}"
        if unit_dense not in rebuild_done:
            for q in tqdm(it, desc=f"[rebuild:m1:dense] {corpus_name}"):
                qid = qid_of(q)
                key = (corpus_name, qid, topN)
                if key not in dense_cache:
                    dense_cache[key] = retrieve_dense_topn(
                        q["query"], corpus_rows=rows_corp, faiss_index=idx_corp,
                        embedder=embedder, topN=topN, q_emb_vec=qid2emb[qid])
            for (cn, qid, _), cands in dense_cache.items():
                if cn == corpus_name:
                    cands_lookup[(corpus_name, "none", qid)] = cands
            mask = (base_df["corpus"] == corpus_name) & (base_df["rerank"] == "none")
            for idx_r in base_df.index[mask]:
                row = base_df.loc[idx_r]
                all_c = cands_lookup.get((corpus_name, "none", row["qid"]), [])
                base_df.at[idx_r, "top_k_chunk_ids"] = [
                    c.get("chunk_id", "") for c in all_c[:int(row["K"])]
                ]
            rebuild_done.add(unit_dense)
            _save_rebuild_checkpoint(
                rid, base_df, rebuild_done, started_at, run_description, qid_to_qa)
            print(f"[rebuild] ✓ {unit_dense} done → checkpoint saved")

        if corpus_name in scope["m1_needs_rerank"]:
            unit_rerank = f"rebuild:m1:rerank::{corpus_name}"
            if unit_rerank not in rebuild_done:
                for key, cands in dense_cache.items():
                    if key[0] == corpus_name:
                        _fill_cand_texts(cands, rows_corp)
                for q in tqdm(it, desc=f"[rebuild:m1:rerank] {corpus_name}"):
                    qid = qid_of(q)
                    key = (corpus_name, qid, topN)
                    if key not in rerank_cache:
                        rerank_cache[key] = apply_rerank(
                            q["query"], dense_cache[key], reranker)
                for (cn, qid, _), cands in rerank_cache.items():
                    if cn == corpus_name:
                        cands_lookup[(corpus_name, "rerank", qid)] = cands
                mask = (base_df["corpus"] == corpus_name) & (base_df["rerank"] == "rerank")
                for idx_r in base_df.index[mask]:
                    row = base_df.loc[idx_r]
                    all_c = cands_lookup.get((corpus_name, "rerank", row["qid"]), [])
                    base_df.at[idx_r, "top_k_chunk_ids"] = [
                        c.get("chunk_id", "") for c in all_c[:int(row["K"])]
                    ]
                rebuild_done.add(unit_rerank)
                _save_rebuild_checkpoint(
                    rid, base_df, rebuild_done, started_at, run_description, qid_to_qa)
                print(f"[rebuild] ✓ {unit_rerank} done → checkpoint saved")

    # ── M2 (checkpoint per combination) ──
    for (target, use_rr1, use_rr2) in scope["m2_keys"]:
        rr1_tag = "rerank" if use_rr1 else "none"
        rr2_tag = "rerank" if use_rr2 else "none"
        rr_tag = f"s1={rr1_tag}|s2={rr2_tag}"
        unit_m2 = f"rebuild:m2::{target}::{rr_tag}"
        if unit_m2 in rebuild_done:
            continue
        for q in tqdm(it, desc=f"[rebuild:m2] {target} {rr_tag}"):
            qid = qid_of(q)
            key = (target, qid, use_rr1, use_rr2,
                   config.M2_TOP_SUMM_CHUNKS, config.M2_TOP_DOCS, K_MAX)
            if key in m2_cache:
                continue
            m2_cache[key] = retrieve_method2_hier(
                q["query"], embedder=embedder, reranker=reranker,
                corpus_summ_kp=corpus_summ_kp, index_summ_kp=index_summ_kp,
                resolve_target_corpus=resolve_corpus,
                top_summ_chunks=config.M2_TOP_SUMM_CHUNKS,
                use_rerank_stage1=use_rr1, rerank_topn_stage1=config.M2_RR_TOPN_S1,
                top_docs=config.M2_TOP_DOCS, target_corpus_name=target,
                topk=K_MAX, use_rerank_stage2=use_rr2,
                rerank_topn_stage2=config.M2_RR_TOPN_S2,
                fallback_to_global=True, q_emb_vec=qid2emb[qid])
        tag = f"method2[{target}]"
        for q in it:
            qid = qid_of(q)
            key = (target, qid, use_rr1, use_rr2,
                   config.M2_TOP_SUMM_CHUNKS, config.M2_TOP_DOCS, K_MAX)
            cands_lookup[(tag, rr_tag, qid)] = m2_cache[key]
        mask = (base_df["corpus"] == tag) & (base_df["rerank"] == rr_tag)
        for idx_r in base_df.index[mask]:
            row = base_df.loc[idx_r]
            all_c = cands_lookup.get((tag, rr_tag, row["qid"]), [])
            base_df.at[idx_r, "top_k_chunk_ids"] = [
                c.get("chunk_id", "") for c in all_c[:int(row["K"])]
            ]
        rebuild_done.add(unit_m2)
        _save_rebuild_checkpoint(
            rid, base_df, rebuild_done, started_at, run_description, qid_to_qa)
        print(f"[rebuild] ✓ {unit_m2} done → checkpoint saved")

    # ── M4 (checkpoint per combination) ──
    for (target, use_rr) in scope["m4_keys"]:
        rr_tag = "rerank" if use_rr else "none"
        unit_m4 = f"rebuild:m4::{target}::{rr_tag}"
        if unit_m4 in rebuild_done:
            continue
        for q in tqdm(it, desc=f"[rebuild:m4] {target} rr={rr_tag}"):
            qid = qid_of(q)
            key = (target, qid, use_rr, config.M4_TOP_SUMM_CHUNKS, K_MAX)
            if key in m4_cache:
                continue
            m4_cache[key] = retrieve_method4(
                q["query"], embedder=embedder, reranker=reranker,
                corpus_summ_kp=corpus_summ_kp, index_summ_kp=index_summ_kp,
                resolve_target_corpus=resolve_corpus,
                top_summ_chunks=config.M4_TOP_SUMM_CHUNKS,
                target_corpus_name=target, topk=K_MAX,
                use_rerank=use_rr, rerank_topn=config.RERANK_TOPN,
                llm_url=config.M4_LLM_URL, llm_temperature=config.M4_LLM_TEMPERATURE,
                llm_timeout=getattr(config, "M4_LLM_TIMEOUT", 120),
                llm_model=getattr(config, "M4_LLM_MODEL", None),
                q_emb_vec=qid2emb[qid])
        tag = f"method4[{target}]"
        for q in it:
            qid = qid_of(q)
            key = (target, qid, use_rr, config.M4_TOP_SUMM_CHUNKS, K_MAX)
            cands_lookup[(tag, rr_tag, qid)] = m4_cache[key]
        mask = (base_df["corpus"] == tag) & (base_df["rerank"] == rr_tag)
        for idx_r in base_df.index[mask]:
            row = base_df.loc[idx_r]
            all_c = cands_lookup.get((tag, rr_tag, row["qid"]), [])
            base_df.at[idx_r, "top_k_chunk_ids"] = [
                c.get("chunk_id", "") for c in all_c[:int(row["K"])]
            ]
        rebuild_done.add(unit_m4)
        _save_rebuild_checkpoint(
            rid, base_df, rebuild_done, started_at, run_description, qid_to_qa)
        print(f"[rebuild] ✓ {unit_m4} done → checkpoint saved")

    print(f"[rebuild] retrieval done: {len(cands_lookup)} combinations ({len(rebuild_done)} units)")

    # ── Build expansion records ──
    # Deduplicate sizes so the same expansion is not computed twice
    CTX_EXP_SIZES = sorted({int(s) for s in getattr(config, "CONTEXT_EXPANSION_SIZES", []) if s > 0})
    corpus_names_needed = set(scope["m1_corpora"])
    for (t, _, _) in scope["m2_keys"]:
        corpus_names_needed.add(t)
    for (t, _) in scope["m4_keys"]:
        corpus_names_needed.add(t)
    exp_indices = {}
    for cname in corpus_names_needed:
        corpus_rows = resolve_corpus(cname)[0]
        exp_indices[cname] = build_expansion_index(corpus_rows)

    def _resolve_base(corpus_tag):
        if "[" in corpus_tag:
            return corpus_tag.split("[")[-1].rstrip("]")
        return corpus_tag

    new_records = []
    if CTX_EXP_SIZES:
        combo_items = list(cands_lookup.items())
        _parts_cache: dict = {}
        for (corpus_tag, rr_tag, qid), all_cands in tqdm(combo_items, desc="[rebuild:ctx_expansion]"):
            eidx = exp_indices.get(_resolve_base(corpus_tag))
            if not eidx:
                continue
            q = qid_to_qa.get(qid)
            if not q:
                continue
            full = eval_expansion_full(q, all_cands, K_LIST, CTX_EXP_SIZES, eidx, _parts_cache=_parts_cache)
            for (k, exp_size), m in full.items():
                cands = all_cands[:k]
                rec = {
                    "corpus": corpus_tag, "rerank": rr_tag, "K": k,
                    "level": int(q.get("level", -1)), "qid": qid,
                    "ctx_expansion": exp_size, **m,
                }
                rec["top_k_doc_ids"] = [c.get("doc_id", "") for c in cands]
                rec["top_k_chunk_ids"] = [c.get("chunk_id", "") for c in cands]
                new_records.append(rec)

    res_df = pd.concat([base_df, pd.DataFrame(new_records)], ignore_index=True)
    total_sec = time.time() - t_start
    print(f"[rebuild] base: {len(base_df)} rows (chunk_id added) "
          f"+ expansion: {len(new_records)} rows = {len(res_df)} rows total ({total_sec:.1f}s)")

    run_meta = {
        "n_queries": len(it),
        "total_sec": round(total_sec, 2),
        "methods": ["rebuild_with_expansion"],
        "ctx_expansion_sizes": [0] + CTX_EXP_SIZES,
        "summary": f"rebuild: base={len(base_df)}, exp={len(new_records)}, total={len(res_df)}",
    }
    errors_df = _build_errors_df(res_df, qid_to_qa)
    save_result(res_df, run_meta, run_id=rid,
                run_description=run_description, start_time=started_at,
                errors_df=errors_df)
    man = load_eval_checkpoint_manifest(rid) or {}
    existing_units = man.get("units_done", [])
    save_eval_checkpoint_manifest(rid, existing_units, extra={"rebuild_units_done": []})
    return res_df


def _build_resources():
    config.ensure_dirs()
    config.log_device_banner()
    corpus_contents_allowed = build_or_load_corpus("contents_allowed")
    corpus_contents_all = build_or_load_corpus("contents_all")
    corpus_cleaned = build_or_load_corpus("cleaned_full")
    corpus_summ_kp = build_or_load_corpus("summaries_kp")
    corpus_xbrl = build_or_load_corpus("xbrl") if config.M3_CORPUS_LIST else []

    embedder = make_embedder(config.EMBED_MODEL_NAME_OR_PATH, device=config.DEVICE, use_amp=True)
    emb_ca, ids_ca, _ = build_or_load_embeddings("contents_allowed", corpus_contents_allowed, embedder)
    emb_all, ids_all, _ = build_or_load_embeddings("contents_all", corpus_contents_all, embedder)
    emb_cleaned, ids_cleaned, _ = build_or_load_embeddings("cleaned_full", corpus_cleaned, embedder)
    emb_summ, ids_summ, _ = build_or_load_embeddings("summaries_kp", corpus_summ_kp, embedder)
    emb_xbrl, ids_xbrl, _ = (
        build_or_load_embeddings("xbrl", corpus_xbrl, embedder)
        if corpus_xbrl else (None, None, None)
    )

    index_ca = build_or_load_faiss_index_block("contents_allowed", emb_ca, block_size=100_000)
    index_all = build_or_load_faiss_index_block("contents_all", emb_all, block_size=100_000)
    index_cleaned = build_or_load_faiss_index_block("cleaned_full", emb_cleaned, block_size=100_000)
    index_summ = build_or_load_faiss_index_block("summaries_kp", emb_summ, block_size=100_000)
    index_xbrl = (
        build_or_load_faiss_index_block("xbrl", emb_xbrl, block_size=100_000)
        if emb_xbrl is not None else None
    )

    docid_ca = build_docid_to_indices("contents_allowed", corpus_contents_allowed)
    docid_all = build_docid_to_indices("contents_all", corpus_contents_all)
    docid_cleaned = build_docid_to_indices("cleaned_full", corpus_cleaned)
    docid_xbrl = build_docid_to_indices("xbrl", corpus_xbrl) if corpus_xbrl else {}

    reranker = CrossEncoderReranker(config.RERANK_MODEL_NAME_OR_PATH)

    def resolve_corpus(name: str):
        if name == "contents_allowed":
            return corpus_contents_allowed, emb_ca, index_ca, docid_ca
        if name == "contents_all":
            return corpus_contents_all, emb_all, index_all, docid_all
        if name == "cleaned_full":
            return corpus_cleaned, emb_cleaned, index_cleaned, docid_cleaned
        if name == "xbrl":
            return corpus_xbrl, emb_xbrl, index_xbrl, docid_xbrl
        raise ValueError(name)

    return {
        "corpus_contents_allowed": corpus_contents_allowed,
        "corpus_contents_all": corpus_contents_all,
        "corpus_cleaned": corpus_cleaned,
        "corpus_summ_kp": corpus_summ_kp,
        "embedder": embedder,
        "reranker": reranker,
        "resolve_corpus": resolve_corpus,
        "index_summ_kp": index_summ,
    }


def run_evaluation(
    use_cache: bool = True,
    run_id: Optional[str] = None,
    run_description: Optional[str] = None,
    use_query_emb_cache: bool = True,
) -> pd.DataFrame:
    rid = run_id or run_id_from_config()
    loaded = try_load_result(use_cache=True, run_id=rid) if use_cache else None
    run_m3_only = False
    records_loaded = None

    run_exp_only = False
    resume_mode = False
    resume_units_done: list = []
    resume_df = None
    if (
        use_cache
        and getattr(config, "EVAL_CHECKPOINT", False)
        and loaded is not None
    ):
        man = load_eval_checkpoint_manifest(rid)
        req_units = _required_checkpoint_units()
        if man and man.get("units_done"):
            done = set(man["units_done"])
            if set(req_units).issubset(done):
                # If a method is enabled (e.g. method5), check that the saved records include its results.
                # If not, the run is not treated as complete: switch to resume mode and compute only the new units.
                records_df = loaded[0]
                want_m5 = bool(getattr(config, "M5_CORPUS_LIST", None))
                has_m5 = (
                    (not records_df.empty)
                    and ("corpus" in records_df.columns)
                    and any(str(c).startswith("method5[") for c in records_df["corpus"])
                )
                if want_m5 and not has_m5:
                    resume_mode = True
                    resume_df = records_df.copy()
                    resume_units_done = sorted(done)
                    print(
                        f"[checkpoint] cached records have no method5 → switching to resume mode "
                        f"(rows={len(records_df)}, run_id={rid})"
                    )
                else:
                    print(
                        f"[checkpoint] all units done → loading records ({len(records_df)} rows, run_id={rid})"
                    )
                    run_meta = loaded[2] if len(loaded) > 2 else {}
                    records_df = _ensure_doc_hit_strict_on_cached_df(
                        rid, records_df, run_meta, run_description
                    )
                    return records_df
            resume_mode = True
            resume_df = loaded[0].copy()
            resume_units_done = sorted(done)
            print(
                f"[checkpoint] resuming: {len(resume_units_done)}/{len(req_units)} units done "
                f"(e.g. {resume_units_done[:6]}{'...' if len(resume_units_done) > 6 else ''})"
            )
    if loaded is not None and not resume_mode:
        records_df = loaded[0]
        has_m3 = (
            not records_df.empty
            and "corpus" in records_df.columns
            and any(str(c).startswith("method3") for c in records_df["corpus"])
        )
        if not config.M3_CORPUS_LIST or has_m3:
            exp_sizes_wanted = [s for s in getattr(config, "CONTEXT_EXPANSION_SIZES", []) if s > 0]
            has_expansion = (
                "ctx_expansion" in records_df.columns
                and set(exp_sizes_wanted).issubset(set(records_df["ctx_expansion"].unique()))
            )
            if not exp_sizes_wanted or has_expansion:
                print(f"[load] using cached result for run_id={rid} (rows={len(records_df)})")
                run_meta = loaded[2] if len(loaded) > 2 else {}
                records_df = _ensure_doc_hit_strict_on_cached_df(
                    rid, records_df, run_meta, run_description
                )
                return records_df
            run_exp_only = True
            records_loaded = records_df
            print(f"[load] cached result found (rows={len(records_loaded)}); running ctx_expansion only and merging...")
        else:
            run_m3_only = True
            records_loaded = records_df
            print(f"[load] cached M1+M2 found (rows={len(records_loaded)}); running M3 only and merging...")

    # ── run_exp_only: skip retrieval and run expansion only, using cached chunk_ids ──
    if run_exp_only:
        return _run_expansion_only(
            records_loaded, rid, run_description, use_query_emb_cache=use_query_emb_cache
        )

    started_at = datetime.now(timezone.utc).isoformat()
    print(f"[load] loading QA data from {config.QA_DIR} with sample_per_level={config.SAMPLE_PER_LEVEL}")
    qa_rows, per_level = load_pass_v2_sampled(config.QA_DIR, config.SAMPLE_PER_LEVEL)
    if not qa_rows:
        raise RuntimeError(
            f"QA data is empty. Check the path QA_DIR={config.QA_DIR}. "
            f"(exists={config.QA_DIR.exists()}, per_level={per_level})"
        )
    it = qa_rows if config.MAX_Q is None else qa_rows[: int(config.MAX_Q)]
    qid_to_qa = {qid_of(q): q for q in it}
    K_LIST = config.K_LIST
    ERROR_K = getattr(config, "ERROR_ANALYSIS_K", None)
    K_MAX = int(max(K_LIST))

    t_start = time.time()
    res = _build_resources()
    embedder = res["embedder"]
    reranker = res["reranker"]
    resolve_corpus = res["resolve_corpus"]
    corpus_summ_kp = res["corpus_summ_kp"]
    index_summ_kp = res["index_summ_kp"]

    all_query_embs, encode_sec = _encode_queries_with_disk_cache(
        embedder, it, rid, use_query_emb_cache
    )
    qid2emb = {qid_of(q): emb for q, emb in zip(it, all_query_embs)}

    if resume_mode and resume_df is not None:
        rdf = resume_df.copy()
        if "ctx_expansion" not in rdf.columns:
            rdf["ctx_expansion"] = 0
        records = rdf.to_dict("records")
    else:
        records = []
    dense_cache = {}
    rerank_cache = {}
    m2_cache = {}
    m2_stage_cache = {}
    m3_cache = {}
    m3_stage_cache = {}
    m4_cache = {}
    m4_stage_cache = {}
    m5_cache = {}

    topN = max(K_MAX, config.RERANK_TOPN)
    checkpoint_done = set(resume_units_done)
    if resume_mode and resume_df is not None:
        _hydrate_skipped_units_from_df(
            resume_df,
            checkpoint_done,
            K_MAX,
            topN,
            dense_cache,
            rerank_cache,
            m2_cache,
            m2_stage_cache,
            m3_cache,
            m3_stage_cache,
            m4_cache,
            m4_stage_cache,
            m5_cache,
        )

    if not run_m3_only:
        for corpus_name in config.M1_CORPUS_LIST:
            unit_m1 = f"m1::{corpus_name}"
            if unit_m1 in checkpoint_done:
                continue
            rows, embs, idx = resolve_corpus(corpus_name)[:3]
            for q in tqdm(it, desc=f"[m1:dense] {corpus_name}"):
                qid = qid_of(q)
                key = (corpus_name, qid, topN)
                if key not in dense_cache:
                    dense_cache[key] = retrieve_dense_topn(
                        q["query"],
                        corpus_rows=rows,
                        faiss_index=idx,
                        embedder=embedder,
                        topN=topN,
                        q_emb_vec=qid2emb[qid],
                    )
            for k in K_LIST:
                for q in it:
                    qid = qid_of(q)
                    cands = dense_cache[(corpus_name, qid, topN)][: int(k)]
                    m = eval_metrics_for_slice(q, cands)
                    rec = {"corpus": corpus_name, "rerank": "none", "K": int(k), "level": int(q.get("level", -1)), "qid": qid, **m}
                    rec["top_k_doc_ids"] = [c.get("doc_id", "") for c in cands]
                    rec["top_k_chunk_ids"] = [c.get("chunk_id", "") for c in cands]
                    records.append(rec)
            for q in tqdm(it, desc=f"[m1:rerank] {corpus_name}"):
                qid = qid_of(q)
                key = (corpus_name, qid, topN)
                if key not in rerank_cache:
                    rerank_cache[key] = apply_rerank(q["query"], dense_cache[key], reranker)
            for k in K_LIST:
                for q in it:
                    qid = qid_of(q)
                    cands = rerank_cache[(corpus_name, qid, topN)][: int(k)]
                    m = eval_metrics_for_slice(q, cands)
                    rec = {"corpus": corpus_name, "rerank": "rerank", "K": int(k), "level": int(q.get("level", -1)), "qid": qid, **m}
                    rec["top_k_doc_ids"] = [c.get("doc_id", "") for c in cands]
                    rec["top_k_chunk_ids"] = [c.get("chunk_id", "") for c in cands]
                    records.append(rec)
            if getattr(config, "EVAL_CHECKPOINT", False):
                checkpoint_done.add(unit_m1)
                _save_eval_checkpoint(
                    rid,
                    records,
                    sorted(checkpoint_done),
                    started_at,
                    run_description,
                    qid_to_qa,
                    encode_sec,
                    f"m1::{corpus_name} done",
                )

        for target_corpus_name in config.M2_CORPUS_LIST:
            for use_rr1 in [False, True]:
                rr1_tag = "rerank" if use_rr1 else "none"
                for use_rr2 in [False, True]:
                    rr2_tag = "rerank" if use_rr2 else "none"
                    unit_m2 = f"m2::{target_corpus_name}::s1={rr1_tag}|s2={rr2_tag}"
                    if unit_m2 in checkpoint_done:
                        continue
                    for q in tqdm(it, desc=f"[m2] {target_corpus_name} s1={rr1_tag} s2={rr2_tag}"):
                        qid = qid_of(q)
                        key = (
                            target_corpus_name, qid,
                            use_rr1, use_rr2,
                            config.M2_TOP_SUMM_CHUNKS, config.M2_TOP_DOCS,
                            K_MAX,
                        )
                        if key in m2_cache:
                            continue
                        sinfo = {}
                        m2_cache[key] = retrieve_method2_hier(
                            q["query"],
                            embedder=embedder,
                            reranker=reranker,
                            corpus_summ_kp=corpus_summ_kp,
                            index_summ_kp=index_summ_kp,
                            resolve_target_corpus=resolve_corpus,
                            top_summ_chunks=config.M2_TOP_SUMM_CHUNKS,
                            use_rerank_stage1=use_rr1,
                            rerank_topn_stage1=config.M2_RR_TOPN_S1,
                            top_docs=config.M2_TOP_DOCS,
                            target_corpus_name=target_corpus_name,
                            topk=K_MAX,
                            use_rerank_stage2=use_rr2,
                            rerank_topn_stage2=config.M2_RR_TOPN_S2,
                            fallback_to_global=True,
                            q_emb_vec=qid2emb[qid],
                            stage_info=sinfo,
                        )
                        m2_stage_cache[key] = sinfo
                    for k in K_LIST:
                        for q in it:
                            qid = qid_of(q)
                            key = (
                                target_corpus_name, qid,
                                use_rr1, use_rr2,
                                config.M2_TOP_SUMM_CHUNKS, config.M2_TOP_DOCS,
                                K_MAX,
                            )
                            cands = m2_cache[key][: int(k)]
                            m = eval_metrics_for_slice(q, cands)
                            rec = {"corpus": f"method2[{target_corpus_name}]", "rerank": f"s1={rr1_tag}|s2={rr2_tag}", "K": int(k), "level": int(q.get("level", -1)), "qid": qid, **m}
                            rec["top_k_doc_ids"] = [c.get("doc_id", "") for c in cands]
                            rec["top_k_chunk_ids"] = [c.get("chunk_id", "") for c in cands]
                            si = m2_stage_cache.get(key, {})
                            rec["s1_doc_candidates"] = si.get("s1_doc_candidates", [])
                            records.append(rec)
                    if getattr(config, "EVAL_CHECKPOINT", False):
                        checkpoint_done.add(unit_m2)
                        _save_eval_checkpoint(
                            rid,
                            records,
                            sorted(checkpoint_done),
                            started_at,
                            run_description,
                            qid_to_qa,
                            encode_sec,
                            f"m2 {target_corpus_name} {unit_m2} done",
                        )

    if config.M3_CORPUS_LIST:
        xbrl_rows, _, xbrl_index, _ = resolve_corpus("xbrl")
        for target_corpus_name in config.M3_CORPUS_LIST:
            for use_rr1 in [False, True]:
                rr1_tag = "rerank" if use_rr1 else "none"
                for use_rr2 in [False, True]:
                    rr2_tag = "rerank" if use_rr2 else "none"
                    unit_m3 = f"m3::{target_corpus_name}::s1={rr1_tag}|s2={rr2_tag}"
                    if unit_m3 in checkpoint_done:
                        continue
                    for q in tqdm(it, desc=f"[m3] {target_corpus_name} s1={rr1_tag} s2={rr2_tag}"):
                        qid = qid_of(q)
                        key = (
                            target_corpus_name, qid,
                            use_rr1, use_rr2,
                            config.M2_TOP_SUMM_CHUNKS, config.M2_TOP_DOCS,
                            config.M3_TOP_XBRL, config.M3_RRF_K,
                            K_MAX,
                        )
                        if key in m3_cache:
                            continue
                        sinfo = {}
                        m3_cache[key] = retrieve_method3(
                            q["query"],
                            embedder=embedder,
                            reranker=reranker,
                            corpus_summ_kp=corpus_summ_kp,
                            index_summ_kp=index_summ_kp,
                            resolve_target_corpus=resolve_corpus,
                            corpus_xbrl=xbrl_rows,
                            index_xbrl=xbrl_index,
                            top_summ_chunks=config.M2_TOP_SUMM_CHUNKS,
                            use_rerank_stage1=use_rr1,
                            rerank_topn_stage1=config.M2_RR_TOPN_S1,
                            top_docs=config.M2_TOP_DOCS,
                            target_corpus_name=target_corpus_name,
                            top_xbrl=config.M3_TOP_XBRL,
                            rrf_k=config.M3_RRF_K,
                            topk=K_MAX,
                            use_rerank_stage2=use_rr2,
                            rerank_topn_stage2=config.M2_RR_TOPN_S2,
                            fallback_to_global=True,
                            q_emb_vec=qid2emb[qid],
                            stage_info=sinfo,
                        )
                        m3_stage_cache[key] = sinfo
                    for k in K_LIST:
                        for q in it:
                            qid = qid_of(q)
                            key = (
                                target_corpus_name, qid,
                                use_rr1, use_rr2,
                                config.M2_TOP_SUMM_CHUNKS, config.M2_TOP_DOCS,
                                config.M3_TOP_XBRL, config.M3_RRF_K,
                                K_MAX,
                            )
                            cands = m3_cache[key][: int(k)]
                            m = eval_metrics_for_slice(q, cands)
                            rec = {"corpus": f"method3[{target_corpus_name}]", "rerank": f"s1={rr1_tag}|s2={rr2_tag}", "K": int(k), "level": int(q.get("level", -1)), "qid": qid, **m}
                            rec["top_k_doc_ids"] = [c.get("doc_id", "") for c in cands]
                            rec["top_k_chunk_ids"] = [c.get("chunk_id", "") for c in cands]
                            si = m3_stage_cache.get(key, {})
                            rec["s1_doc_candidates"] = si.get("s1_doc_candidates", [])
                            rec["m2_doc_ids"] = si.get("m2_doc_ids", [])
                            rec["xbrl_doc_ids"] = si.get("xbrl_doc_ids", [])
                            records.append(rec)
                    if getattr(config, "EVAL_CHECKPOINT", False):
                        checkpoint_done.add(unit_m3)
                        _save_eval_checkpoint(
                            rid,
                            records,
                            sorted(checkpoint_done),
                            started_at,
                            run_description,
                            qid_to_qa,
                            encode_sec,
                            f"m3 {unit_m3} done",
                        )

    if config.M4_CORPUS_LIST and not run_m3_only:
        for target_corpus_name in config.M4_CORPUS_LIST:
            for use_rr in [False, True]:
                rr_tag = "rerank" if use_rr else "none"
                unit_m4 = f"m4::{target_corpus_name}::{rr_tag}"
                if unit_m4 in checkpoint_done:
                    continue
                for q in tqdm(it, desc=f"[m4] {target_corpus_name} rr={rr_tag}"):
                    qid = qid_of(q)
                    key = (target_corpus_name, qid, use_rr, config.M4_TOP_SUMM_CHUNKS, K_MAX)
                    if key in m4_cache:
                        continue
                    sinfo = {}
                    m4_cache[key] = retrieve_method4(
                        q["query"],
                        embedder=embedder,
                        reranker=reranker,
                        corpus_summ_kp=corpus_summ_kp,
                        index_summ_kp=index_summ_kp,
                        resolve_target_corpus=resolve_corpus,
                        top_summ_chunks=config.M4_TOP_SUMM_CHUNKS,
                        target_corpus_name=target_corpus_name,
                        topk=K_MAX,
                        use_rerank=use_rr,
                        rerank_topn=config.RERANK_TOPN,
                        llm_url=config.M4_LLM_URL,
                        llm_temperature=config.M4_LLM_TEMPERATURE,
                        llm_timeout=getattr(config, "M4_LLM_TIMEOUT", 120),
                        llm_model=getattr(config, "M4_LLM_MODEL", None),
                        q_emb_vec=qid2emb[qid],
                        stage_info=sinfo,
                    )
                    m4_stage_cache[key] = sinfo
                for k in K_LIST:
                    for q in it:
                        qid = qid_of(q)
                        key = (target_corpus_name, qid, use_rr, config.M4_TOP_SUMM_CHUNKS, K_MAX)
                        cands = m4_cache[key][:int(k)]
                        m = eval_metrics_for_slice(q, cands)
                        rec = {
                            "corpus": f"method4[{target_corpus_name}]",
                            "rerank": rr_tag,
                            "K": int(k),
                            "level": int(q.get("level", -1)),
                            "qid": qid,
                            **m,
                        }
                        rec["top_k_doc_ids"] = [c.get("doc_id", "") for c in cands]
                        rec["top_k_chunk_ids"] = [c.get("chunk_id", "") for c in cands]
                        si = m4_stage_cache.get(key, {})
                        rec["llm_selected"] = si.get("llm_selected", [])
                        rec["llm_candidates"] = si.get("llm_candidates", [])
                        rec["llm_response"] = si.get("llm_response", "")
                        rec["llm_error"] = si.get("llm_error", "")
                        records.append(rec)
                if getattr(config, "EVAL_CHECKPOINT", False):
                    checkpoint_done.add(unit_m4)
                    _save_eval_checkpoint(
                        rid,
                        records,
                        sorted(checkpoint_done),
                        started_at,
                        run_description,
                        qid_to_qa,
                        encode_sec,
                        f"m4 {unit_m4} done",
                    )

    # ── M5 (oracle document: search only within the gold document) ──
    if getattr(config, "M5_CORPUS_LIST", None) and not run_m3_only:
        for target_corpus_name in config.M5_CORPUS_LIST:
            for use_rr in [False, True]:
                # "base" = without reranking, "default" = with reranking
                rr_tag = "default" if use_rr else "base"
                unit_m5 = f"m5::{target_corpus_name}::{rr_tag}"
                if unit_m5 in checkpoint_done:
                    continue

                for q in tqdm(it, desc=f"[m5] {target_corpus_name} model={rr_tag}"):
                    qid = qid_of(q)
                    key = (target_corpus_name, qid, use_rr, K_MAX)
                    if key in m5_cache:
                        continue
                    # method5 assumes the gold document is known; without relevant_doc_ids,
                    # fall back to doc.accession, as in the metrics.
                    target_doc_ids = list(q.get("relevant_doc_ids") or [])
                    if not target_doc_ids:
                        doc = q.get("doc") or {}
                        acc = doc.get("accession")
                        if acc:
                            target_doc_ids = [acc]
                    m5_cache[key] = retrieve_method_5(
                        q["query"],
                        target_doc_ids=target_doc_ids,
                        embedder=embedder,
                        reranker=reranker,
                        resolve_target_corpus=resolve_corpus,
                        target_corpus_name=target_corpus_name,
                        topk=K_MAX,
                        use_rerank=use_rr,
                        rerank_topn=config.RERANK_TOPN,
                        q_emb_vec=qid2emb[qid],
                    )

                for k in K_LIST:
                    for q in it:
                        qid = qid_of(q)
                        key = (target_corpus_name, qid, use_rr, K_MAX)
                        cands = m5_cache[key][: int(k)]
                        m = eval_metrics_for_slice(q, cands)
                        rec = {
                            "corpus": f"method5[{target_corpus_name}]",
                            "rerank": rr_tag,
                            "K": int(k),
                            "level": int(q.get("level", -1)),
                            "qid": qid,
                            **m,
                        }
                        rec["top_k_doc_ids"] = [c.get("doc_id", "") for c in cands]
                        rec["top_k_chunk_ids"] = [c.get("chunk_id", "") for c in cands]
                        records.append(rec)

                if getattr(config, "EVAL_CHECKPOINT", False):
                    checkpoint_done.add(unit_m5)
                    _save_eval_checkpoint(
                        rid,
                        records,
                        sorted(checkpoint_done),
                        started_at,
                        run_description,
                        qid_to_qa,
                        encode_sec,
                        f"m5 {unit_m5} done",
                    )

    if run_m3_only:
        res_df = pd.concat([records_loaded, pd.DataFrame(records)], ignore_index=True)
        total_sec = time.time() - t_start
        run_meta = {
            "n_queries": len(it),
            "encode_sec": round(encode_sec, 2),
            "total_sec": round(total_sec, 2),
            "methods": ["m1", "m2", "m3"],
            "summary": f"Queries={len(it)}, rows={len(res_df)} (M3 only run, merged with cache)",
        }
        errors_df = _build_errors_df(res_df, qid_to_qa)
        save_result(
            res_df, run_meta, run_id=rid,
            run_description=run_description, start_time=started_at,
            errors_df=errors_df,
        )
        return res_df

    # ── Context expansion evaluation (reuses retrieval results, only expands text) ──
    for rec in records:
        rec.setdefault("ctx_expansion", 0)

    # Deduplicate sizes so the same expansion is not computed twice
    CTX_EXP_SIZES = sorted({int(s) for s in getattr(config, "CONTEXT_EXPANSION_SIZES", []) if s > 0})
    if CTX_EXP_SIZES and not run_m3_only and "expansion" not in checkpoint_done:
        cands_lookup = {}
        for (corpus_name, qid, topN_), cands in dense_cache.items():
            cands_lookup[(corpus_name, "none", qid)] = cands
        for (corpus_name, qid, topN_), cands in rerank_cache.items():
            cands_lookup[(corpus_name, "rerank", qid)] = cands
        for key, cands in m2_cache.items():
            target, qid, rr1, rr2 = key[0], key[1], key[2], key[3]
            tag = f"method2[{target}]"
            rr_tag = f"s1={'rerank' if rr1 else 'none'}|s2={'rerank' if rr2 else 'none'}"
            cands_lookup[(tag, rr_tag, qid)] = cands
        if config.M4_CORPUS_LIST:
            for key, cands in m4_cache.items():
                target, qid, use_rr = key[0], key[1], key[2]
                tag = f"method4[{target}]"
                rr_tag = "rerank" if use_rr else "none"
                cands_lookup[(tag, rr_tag, qid)] = cands
        if getattr(config, "M5_CORPUS_LIST", None):
            for key, cands in m5_cache.items():
                target, qid, use_rr = key[0], key[1], key[2]
                tag = f"method5[{target}]"
                rr_tag = "default" if use_rr else "base"
                cands_lookup[(tag, rr_tag, qid)] = cands

        exp_indices = {}
        for cname in set(
            config.M1_CORPUS_LIST
            + config.M2_CORPUS_LIST
            + list(config.M4_CORPUS_LIST or [])
            + list(getattr(config, "M5_CORPUS_LIST", []) or [])
        ):
            corpus_rows = resolve_corpus(cname)[0]
            exp_indices[cname] = build_expansion_index(corpus_rows)

        def _resolve_base_name(corpus_tag: str) -> str:
            if "[" in corpus_tag:
                return corpus_tag.split("[")[-1].rstrip("]")
            return corpus_tag

        def _resolve_exp_idx(corpus_tag):
            return exp_indices.get(_resolve_base_name(corpus_tag))

        combo_items = list(cands_lookup.items())
        # Separate parts cache per base corpus. The same chunk_id can exist in different base corpora
        # (ids built from doc_id+item_id+offset may collide across contents_allowed/contents_all/cleaned_full),
        # so keying by (base_cname, chunk_id) avoids caching the wrong neighbouring text.
        parts_caches_by_base: dict = {}
        for (corpus_tag, rr_tag, qid), all_cands in tqdm(combo_items, desc="[ctx_expansion]"):
            base_cname = _resolve_base_name(corpus_tag)
            eidx = exp_indices.get(base_cname)
            if not eidx:
                continue
            q = qid_to_qa.get(qid)
            if not q:
                continue
            pc = parts_caches_by_base.setdefault(base_cname, {})
            full = eval_expansion_full(q, all_cands, K_LIST, CTX_EXP_SIZES, eidx, _parts_cache=pc)
            for (k, exp_size), m in full.items():
                cands = all_cands[:k]
                rec = {
                    "corpus": corpus_tag, "rerank": rr_tag, "K": k,
                    "level": int(q.get("level", -1)), "qid": qid,
                    "ctx_expansion": exp_size, **m,
                }
                rec["top_k_doc_ids"] = [c.get("doc_id", "") for c in cands]
                rec["top_k_chunk_ids"] = [c.get("chunk_id", "") for c in cands]
                records.append(rec)
        print(f"[ctx_expansion] {len(CTX_EXP_SIZES)} sizes × {len(combo_items)} combos done")
        if getattr(config, "EVAL_CHECKPOINT", False):
            checkpoint_done.add("expansion")
            _save_eval_checkpoint(
                rid,
                records,
                sorted(checkpoint_done),
                started_at,
                run_description,
                qid_to_qa,
                encode_sec,
                "ctx_expansion done",
            )

    total_sec = time.time() - t_start
    res_df = pd.DataFrame(records)
    methods_list = ["m1", "m2"]
    if config.M3_CORPUS_LIST:
        methods_list.append("m3")
    if config.M4_CORPUS_LIST:
        methods_list.append("m4")
    if getattr(config, "M5_CORPUS_LIST", None):
        methods_list.append("m5")
    run_meta = {
        "n_queries": len(it),
        "encode_sec": round(encode_sec, 2),
        "total_sec": round(total_sec, 2),
        "methods": methods_list,
        "ctx_expansion_sizes": [0] + CTX_EXP_SIZES if CTX_EXP_SIZES else [0],
        "summary": f"Queries={len(it)}, rows={len(res_df)}",
    }
    errors_df = _build_errors_df(res_df, qid_to_qa)
    save_result(
        res_df, run_meta, run_id=rid,
        run_description=run_description, start_time=started_at,
        errors_df=errors_df,
    )
    return res_df
