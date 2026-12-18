"""Additional retrieval evaluations reported in the paper: LAR, HTSR parameter sensitivity, latency.

Main-experiment runs in results/<run_id>/ are only read (their query-embedding caches are reused).
Output: OUT_ROOT/<setting>/<mode>.parquet (OUT_ROOT = results/paper/).

  python paper/experiments/extra_eval.py lar   --setting sllm_local
  python paper/experiments/extra_eval.py sweep --setting sllm_local
  python paper/experiments/extra_eval.py fdr   --setting sllm_local   # FDR latency baseline

mode
  lar    LAR (method4) with the Gemini router gemini-3.1-flash-lite-preview on contents_all with
         reranking (the paper setting). LLM errors are retried 3 times; remaining errors are recorded.
  sweep  HTSR (method2, contents_all, reranking in both stages) parameter sensitivity and per-question
         latency: stage-1 summary candidates (top_summ_chunks; dense 9x, rerank 3x) {50,100,200} x
         filings {60}, and filings {20,40,60,100} x summaries {100}. 100/60 is the paper setting.
  fdr    FDR (cleaned_full, dense top-50 -> rerank): per-question latency and metrics.
"""
import argparse, importlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import PAPER_RESULTS  # noqa: E402

SRC_ROOT = Path(__file__).resolve().parents[2]  # repository root (contains the src package)
sys.path.insert(0, str(SRC_ROOT))

SETTINGS = {  # setting -> (config module, reference run_id)
    "sllm_local": ("config_sllm_local", "875a530d6227e203"),
    "sllm_gemini": ("config_sllm_gemini", "bb80d6817535baee"),
    "llm_local": ("config_llm_local", "a09b873ba29dbec2"),
    "llm_gemini": ("config_llm_gemini", "de10a6390528f595"),
}
OUT_ROOT = PAPER_RESULTS
LAR_MODEL = "gemini-3.1-flash-lite-preview"
K_LIST = [1, 3, 5, 10, 30]
CTX = [5000]


def load_config(setting):
    import src
    cfg = importlib.import_module(f"src.{SETTINGS[setting][0]}")
    if "jina" in cfg.EMBED_MODEL_NAME_OR_PATH:  # same embedding cache key as run_main.py
        cfg.EMBED_BATCH_SIZE, cfg.EMBED_BATCH_SIZE_SUMMARIES_KP = 8, 8
    sys.modules["src.config"] = cfg
    src.config = cfg
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["lar", "sweep", "fdr"])
    ap.add_argument("--setting", required=True, choices=list(SETTINGS))
    ap.add_argument("--max-q", type=int, default=None, help="limit the number of questions (for testing)")
    ap.add_argument("--per-level", type=int, default=None, help="use only the first N questions per level (shortens sweep)")
    a = ap.parse_args()

    cfg = load_config(a.setting)
    import pandas as pd
    from tqdm.auto import tqdm
    from src.evaluation.runner import _build_resources
    from src.evaluation.query_emb_cache import try_load_query_embeddings
    from src.result import run_id_from_config
    from src.evaluation.qa import load_pass_v2_sampled
    from src.evaluation.metrics import eval_expansion_full, build_expansion_index, qid_of
    from src.method import retrieve_method2_hier, retrieve_method4, retrieve_dense_topn, apply_rerank

    out_dir = OUT_ROOT / a.setting
    out_dir.mkdir(parents=True, exist_ok=True)
    qa_rows, per_level = load_pass_v2_sampled(cfg.QA_DIR, cfg.SAMPLE_PER_LEVEL)
    it = qa_rows[: a.max_q] if a.max_q else qa_rows
    if a.per_level:
        cnt, sub = {}, []
        for q in it:
            lv = q.get("level")
            if cnt.get(lv, 0) < a.per_level:
                sub.append(q); cnt[lv] = cnt.get(lv, 0) + 1
        it = sub
    print(f"[{a.setting}] {len(it)} questions, per level {per_level}, embed={cfg.EMBED_MODEL_NAME_OR_PATH}")

    res = _build_resources()
    embedder, reranker, resolve = res["embedder"], res["reranker"], res["resolve_corpus"]
    # Query embeddings: read from the main-experiment run of the same setting (computed but not saved if missing).
    rid = run_id_from_config()
    embs = try_load_query_embeddings(rid, it, qid_of)
    if embs is None:
        print(f"[query_emb] run {rid}: cache missing or mismatched -> computing (not saved)")
        embs = embedder.encode([q["query"] for q in it], batch_size=cfg.QUERY_EMBED_BATCH_SIZE,
                               max_length=cfg.QUERY_MAX_LENGTH, show_pbar=True)
    else:
        print(f"[query_emb] run {rid}: using cache")
    qemb = {qid_of(q): e for q, e in zip(it, embs)}
    exp_idx = {}

    def evaluate(q, cands, target):
        if target not in exp_idx:
            exp_idx[target] = build_expansion_index(resolve(target)[0])
        full = eval_expansion_full(q, cands, K_LIST, CTX, exp_idx[target], _parts_cache=None)
        return full

    rows = []

    def add(q, tag, cands, sec, extra=None):
        full = evaluate(q, cands, tag["target"])
        for (k, ctx), m in full.items():
            r = {**tag, "qid": qid_of(q), "level": int(q.get("level", -1)), "K": k, "ctx": ctx, "sec": sec,
                 "DR": m["doc_hit_strict"], "SEH": m["must_include_strict_hit"], "EC": m["must_include_hit_ratio"],
                 "doc_any": m["doc_hit_any"], "top_doc_ids": [c.get("doc_id", "") for c in cands[:k]]}
            if extra:
                r.update(extra)
            rows.append(r)

    t_all = time.time()
    if a.mode == "fdr":
        target = "cleaned_full"
        rows_c, _e, idx_c = resolve(target)[:3]
        topN = max(max(K_LIST), cfg.RERANK_TOPN)
        for q in tqdm(it, desc="FDR"):
            t0 = time.time()
            c = retrieve_dense_topn(q["query"], corpus_rows=rows_c, faiss_index=idx_c, embedder=embedder,
                                    topN=topN, q_emb_vec=qemb[qid_of(q)])
            t1 = time.time()
            c = apply_rerank(q["query"], c, reranker)
            t2 = time.time()
            add(q, {"method": "FDR", "target": target}, c, t2 - t0, {"sec_dense": t1 - t0, "sec_rerank": t2 - t1})

    elif a.mode == "sweep":
        target = "contents_all"
        grid = [(50, 60), (100, 60), (200, 60), (100, 20), (100, 40), (100, 100)]
        for summ, docs in grid:
            for q in tqdm(it, desc=f"HTSR summ={summ} docs={docs}"):
                si = {}
                t0 = time.time()
                c = retrieve_method2_hier(
                    q["query"], embedder=embedder, reranker=reranker, corpus_summ_kp=res["corpus_summ_kp"],
                    index_summ_kp=res["index_summ_kp"], resolve_target_corpus=resolve, top_summ_chunks=summ,
                    use_rerank_stage1=True, rerank_topn_stage1=cfg.M2_RR_TOPN_S1, top_docs=docs,
                    target_corpus_name=target, topk=max(K_LIST), use_rerank_stage2=True,
                    rerank_topn_stage2=cfg.M2_RR_TOPN_S2, fallback_to_global=True,
                    q_emb_vec=qemb[qid_of(q)], stage_info=si)
                sec = time.time() - t0
                gold = set(q.get("relevant_doc_ids") or [])
                s1 = list(si.get("s1_doc_candidates", []))
                add(q, {"method": "HTSR", "target": target, "summ": summ, "docs": docs}, c, sec,
                    {"n_s1_docs": len(s1), "s1_gold_all": float(bool(gold) and gold.issubset(set(s1)))})
            pd.DataFrame(rows).to_parquet(out_dir / "sweep.partial.parquet")

    elif a.mode == "lar":
        target = "contents_all"
        n_err = 0
        for q in tqdm(it, desc=f"LAR ({LAR_MODEL})"):
            for attempt in range(4):
                si = {}
                t0 = time.time()
                c = retrieve_method4(
                    q["query"], embedder=embedder, reranker=reranker, corpus_summ_kp=res["corpus_summ_kp"],
                    index_summ_kp=res["index_summ_kp"], resolve_target_corpus=resolve,
                    top_summ_chunks=cfg.M4_TOP_SUMM_CHUNKS, target_corpus_name=target, topk=max(K_LIST),
                    use_rerank=True, rerank_topn=cfg.RERANK_TOPN, llm_url=cfg.M4_LLM_URL,
                    llm_temperature=cfg.M4_LLM_TEMPERATURE, llm_timeout=getattr(cfg, "M4_LLM_TIMEOUT", 120),
                    llm_model=LAR_MODEL, q_emb_vec=qemb[qid_of(q)], stage_info=si)
                sec = time.time() - t0
                if not si.get("llm_error"):
                    break
                time.sleep(5 * (attempt + 1))
            n_err += bool(si.get("llm_error"))
            add(q, {"method": "LAR", "target": target, "llm_model": LAR_MODEL}, c, sec,
                {"llm_error": str(si.get("llm_error", "")), "llm_response": str(si.get("llm_response", "")),
                 "llm_selected": json.dumps(si.get("llm_selected", []), ensure_ascii=False, default=str)})
        print(f"questions with remaining LLM errors: {n_err}/{len(it)}")

    df = pd.DataFrame(rows)
    name = a.mode + (f".max{a.max_q}" if a.max_q else "") + (f".pl{a.per_level}" if a.per_level else "")
    df.to_parquet(out_dir / f"{name}.parquet")
    meta = {"setting": a.setting, "mode": a.mode, "n_q": len(it), "total_sec": round(time.time() - t_all, 1),
            "config": SETTINGS[a.setting][0], "lar_model": LAR_MODEL if a.mode == "lar" else None,
            "device": str(getattr(cfg, "DEVICE", "")), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    main_k = df[(df.K == 10) & (df.ctx == 5000)]
    keys = [c for c in ["method", "summ", "docs"] if c in main_k]
    print(main_k.groupby(keys)[["DR", "SEH", "EC", "sec"]].mean().mul({"DR": 100, "SEH": 100, "EC": 100, "sec": 1}).round(3))
    print("saved:", out_dir / f"{name}.parquet")


if __name__ == "__main__":
    main()
