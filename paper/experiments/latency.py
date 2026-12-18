"""Online latency of every method under one execution environment.

One process, RTX 3090 Ti (no other GPU job; checked with nvidia-smi before the run), same 100 questions (the end-to-end
subset), query embeddings computed inside the timed call (no query-embedding cache), corpora/indexes/models loaded
and warmed up before timing (5 untimed questions), batch size 1, 3 repetitions in rotating method order.
Reported per method: mean, median, p95 seconds per question; top-10 context characters and reranker WordPiece
tokens; for LAR / LAR-M the router API time and prompt/output tokens.
Offline costs (index construction) are reported separately from cache build logs.
  python paper/experiments/latency.py --cap 20 --s1 off
Output: results/paper/sllm_local/v5_latency.parquet (+ v5_latency_env.json)
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from extra_eval import OUT_ROOT, load_config, LAR_MODEL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=20)
    ap.add_argument("--s1", default="off", choices=["on", "off"])
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    cfg = load_config("sllm_local")
    import numpy as np, pandas as pd, torch, bm25s
    from src.evaluation.runner import _build_resources
    from src.evaluation.qa import load_pass_v2_sampled
    from src.method import retrieve_method2_hier, retrieve_dense_topn, apply_rerank, retrieve_method4
    from eval_stage2 import Dictionary, LARM_PROMPT, larm_parse
    qa, _ = load_pass_v2_sampled(cfg.QA_DIR, cfg.SAMPLE_PER_LEVEL)
    pick, cnt = [], {}
    for q in qa:
        if cnt.get(q["level"], 0) < 25:
            pick.append(q); cnt[q["level"]] = cnt.get(q["level"], 0) + 1
    res = _build_resources()
    emb, rr, resolve = res["embedder"], res["reranker"], res["resolve_corpus"]
    rr._ensure_loaded()
    D = Dictionary(res["corpus_summ_kp"])
    rows_c, embs_c, idx_c, d2i_c = resolve("cleaned_full")
    rows_s, embs_s, idx_s, d2i_s = resolve("contents_all")
    t0 = time.time()
    bm = bm25s.BM25()
    bm.index(bm25s.tokenize([r.get("text", "") or "" for r in rows_c], stopwords="en", show_progress=False), show_progress=False)
    bm_build = time.time() - t0
    N = cfg.RERANK_TOPN
    from google import genai
    from google.genai import types
    import os
    gcl = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    lines, l2k = D.llm_lines(), D.line2key()

    def qv(q):
        return np.asarray(emb.encode([q], batch_size=1, max_length=cfg.QUERY_MAX_LENGTH, show_pbar=False), dtype=np.float32).reshape(1, -1)

    def fdr(q):
        return apply_rerank(q, retrieve_dense_topn(q, corpus_rows=rows_c, faiss_index=idx_c, embedder=emb, topN=N, q_emb_vec=qv(q)), rr), {}

    def bm_c(q):
        ids, sc = bm.retrieve(bm25s.tokenize([q], stopwords="en", show_progress=False), k=N, show_progress=False)
        return [{"doc_id": rows_c[int(i)].get("doc_id"), "chunk_id": rows_c[int(i)].get("chunk_id"), "text": rows_c[int(i)].get("text"),
                 "meta": rows_c[int(i)], "score_dense": float(s)} for i, s in zip(ids[0], sc[0])]

    def bm25(q):
        return apply_rerank(q, bm_c(q), rr), {}

    def hybrid(q):
        dn = retrieve_dense_topn(q, corpus_rows=rows_c, faiss_index=idx_c, embedder=emb, topN=N, q_emb_vec=qv(q))
        b = bm_c(q)
        f = {}
        for lst in (dn, b):
            for rank, c in enumerate(lst):
                f.setdefault(c["chunk_id"], [0.0, c])[0] += 1 / (61 + rank)
        return apply_rerank(q, [c for _, c in sorted(f.values(), key=lambda x: -x[0])][:N], rr), {}

    def htsr(q):
        return retrieve_method2_hier(q, embedder=emb, reranker=rr, corpus_summ_kp=res["corpus_summ_kp"], index_summ_kp=res["index_summ_kp"],
                                     resolve_target_corpus=resolve, top_summ_chunks=100, use_rerank_stage1=a.s1 == "on",
                                     rerank_topn_stage1=cfg.M2_RR_TOPN_S1, top_docs=a.cap, target_corpus_name="contents_all", topk=10,
                                     use_rerank_stage2=True, rerank_topn_stage2=cfg.M2_RR_TOPN_S2, fallback_to_global=True,
                                     q_emb_vec=qv(q), stage_info={}), {}

    def lar(q):
        si = {}
        t = time.time()
        c = retrieve_method4(q, embedder=emb, reranker=rr, corpus_summ_kp=res["corpus_summ_kp"], index_summ_kp=res["index_summ_kp"],
                             resolve_target_corpus=resolve, top_summ_chunks=cfg.M4_TOP_SUMM_CHUNKS, target_corpus_name="contents_all",
                             topk=10, use_rerank=True, rerank_topn=N, llm_url=cfg.M4_LLM_URL, llm_temperature=0, llm_timeout=120,
                             llm_model=LAR_MODEL, q_emb_vec=qv(q), stage_info=si)
        return c, {}

    def filt(q, chosen, v):
        idx = np.asarray([i for d in chosen for i in d2i_s.get(d, [])], dtype=np.int64)
        if not len(idx):
            return apply_rerank(q, retrieve_dense_topn(q, corpus_rows=rows_s, faiss_index=idx_s, embedder=emb, topN=N, q_emb_vec=v), rr)
        s = np.asarray(embs_s[idx], dtype=np.float32) @ v.reshape(-1)
        o = np.argsort(-s)[:N]
        return apply_rerank(q, [{"doc_id": rows_s[int(idx[j])].get("doc_id"), "chunk_id": rows_s[int(idx[j])].get("chunk_id"),
                                 "text": rows_s[int(idx[j])].get("text"), "meta": rows_s[int(idx[j])], "score_dense": float(s[j])} for j in o], rr)

    def rmr(q):
        c, y = D.rule_extract(q)
        return filt(q, D.select([(cc, yy) for cc in c for yy in y] or [(cc, None) for cc in c]), qv(q)), {}

    def larm(q):
        cfg_ = types.GenerateContentConfig(temperature=0.0, max_output_tokens=256, response_mime_type="application/json")
        t = time.time()
        r = gcl.models.generate_content(model=LAR_MODEL, contents=LARM_PROMPT.format(q=q, companies="\n".join(lines)), config=cfg_)
        api = time.time() - t
        u = getattr(r, "usage_metadata", None)
        return filt(q, D.select(larm_parse(r.text or "", l2k)), qv(q)), {"api_sec": api, "in_tok": getattr(u, "prompt_token_count", None),
                                                                        "out_tok": getattr(u, "candidates_token_count", None)}

    methods = {"FDR/CFT": fdr, "BM25/CFT": bm25, "Hybrid/CFT": hybrid, "HTSR": htsr, "LAR": lar, "RMR": rmr, "LAR-M": larm}
    env = {"gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip(),
           "torch": torch.__version__, "cuda": torch.version.cuda, "bm25_index_build_sec": round(bm_build, 1),
           "n_questions": len(pick), "reps": a.reps, "htsr": {"cap": a.cap, "s1": a.s1}}
    print(env, flush=True)
    for q in pick[:5]:  # warm-up
        for f in methods.values():
            f(q["query"])
    rows = []
    names = list(methods)
    for rep in range(a.reps):
        order = names[rep % len(names):] + names[: rep % len(names)]
        for q in pick:
            for m in order:
                torch.cuda.synchronize()
                t = time.perf_counter()
                c, ex = methods[m](q["query"])
                torch.cuda.synchronize()
                sec = time.perf_counter() - t
                txt = [x.get("text", "") for x in c[:10]]
                rows.append({"rep": rep, "method": m, "qid": q["qid"], "sec": sec, "ctx_chars": sum(map(len, txt)),
                             "ctx_tokens": sum(len(rr.tok(t_, add_special_tokens=False)["input_ids"]) for t_ in txt), **ex})
        print("rep", rep, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT_ROOT / "sllm_local" / "v5_latency.parquet")
    (OUT_ROOT / "sllm_local" / "v5_latency_env.json").write_text(json.dumps(env, indent=1))
    g = df.groupby("method").sec
    print(pd.DataFrame({"mean": g.mean(), "p50": g.median(), "p95": g.quantile(0.95)}).round(3))


if __name__ == "__main__":
    main()
