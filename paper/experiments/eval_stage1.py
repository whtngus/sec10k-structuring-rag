"""Additional retrieval evaluations reported in the paper (stage 1).

Main-experiment runs in results/<run_id>/ are only read. Output: OUT_ROOT/<setting>/v4_<mode>.parquet
(OUT_ROOT = results/paper/).

mode
  rescore   Re-read the retrieved top-K chunk ids of a main-experiment run and compute source-aware
            scoring and the DR x SEH 2x2 breakdown. For each anchor, the gold filing (DOC1/DOC2) that
            contains it is its source; the anchor is searched only in chunk text (expanded by 5,000
            characters of context) that comes from that source filing.
  rmr       Rule-based metadata routing (RMR): select filings without an LLM, using a company
            dictionary (names and tickers) and a year regex, then apply the same steps as LAR (dense
            retrieval within the selected filings -> reranking). Questions naming several companies
            or years allow all of them.
  bm25      BM25 (sparse) and a BM25+dense hybrid (RRF), top 50 each -> same reranker; CFT and SDC.
  valsweep  Compare HTSR filing caps (20/40/60) on held-out questions not used in the main experiment.
  htsrcap   Run HTSR on the 799 main-experiment questions with the cap selected on held-out questions.
  lar       LAR with the same settings as extra_eval.py lar, also storing chunk ids and source-aware metrics.

Every mode stores per-question rows (K in {1,3,5,10,30}, 5,000-character context) with DR/SEH/EC,
source-aware SEH_sa/EC_sa, top_doc_ids/top_chunk_ids and sec (time per question).

  python paper/experiments/eval_stage1.py rescore --setting sllm_local --run bbffbb07ff1831d8
  python paper/experiments/eval_stage1.py rmr --setting sllm_local
"""
import argparse, importlib, json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import RESULTS_DIR  # noqa: E402

SRC_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extra_eval import SETTINGS, OUT_ROOT, load_config  # noqa: E402

K_LIST = [1, 3, 5, 10, 30]
CTX = 5000
RES = RESULTS_DIR


# ---------------------------------------------------------------- source-aware scoring
def anchor_sources(q, match):
    """Source filings per anchor: the gold filing(s) whose context (DOC1/DOC2) contains the anchor, or all gold filings if neither does."""
    gold = list(q.get("relevant_doc_ids") or [])
    ctxs = q.get("contexts") or {}
    acc = {"DOC1": (q.get("doc") or {}).get("accession"), "DOC2": (q.get("doc2") or {}).get("accession")}
    out = []
    for a in q.get("must_include") or []:
        src = {acc[k] for k, t in ctxs.items() if acc.get(k) and t and match(a, t)}
        out.append(src or set(gold))
    return out


def score(q, cands, exp_idx, k_list=K_LIST):
    """{K: metrics}: standard metrics (eval_expansion_full) together with the source-aware ones."""
    from src.evaluation.metrics import eval_expansion_full, _build_expanded_parts, _match_phrase
    base = eval_expansion_full(q, cands, k_list, [CTX], exp_idx, _parts_cache=None)
    srcs = anchor_sources(q, _match_phrase)
    texts = []
    for c in cands[: max(k_list)]:
        l, m, r = _build_expanded_parts(c, CTX, exp_idx)
        texts.append((c.get("doc_id", ""), "\n".join(p for p in [l[-CTX:], m, r[:CTX]] if p)))
    out = {}
    for k in k_list:
        b = base[(k, CTX)]
        hits = []
        for a, src in zip(q.get("must_include") or [], srcs):
            joined = "\n\n".join(t for d, t in texts[:k] if d in src)
            hits.append(1 if joined and _match_phrase(a, joined) else 0)
        n = max(1, len(hits))
        out[k] = {"DR": b["doc_hit_strict"], "SEH": b["must_include_strict_hit"], "EC": b["must_include_hit_ratio"],
                  "doc_any": b["doc_hit_any"], "SEH_sa": float(bool(hits) and all(hits)), "EC_sa": sum(hits) / n}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["rescore", "rmr", "bm25", "valsweep", "htsrcap", "lar"])
    ap.add_argument("--all-combos", action="store_true", help="rescore: also include combinations without reranking")
    ap.add_argument("--setting", required=True, choices=list(SETTINGS))
    ap.add_argument("--run", help="rescore: run_id of the main experiment")
    ap.add_argument("--cap", type=int, default=20, help="htsrcap: filing cap")
    ap.add_argument("--max-q", type=int, default=None)
    a = ap.parse_args()

    cfg = load_config(a.setting)
    import numpy as np
    import pandas as pd
    from tqdm.auto import tqdm
    from src.evaluation.runner import _build_resources
    from src.evaluation.query_emb_cache import try_load_query_embeddings
    from src.result import run_id_from_config
    from src.evaluation.qa import load_pass_v2_sampled
    from src.evaluation.metrics import build_expansion_index, qid_of
    from src.method import retrieve_method2_hier, retrieve_dense_topn, apply_rerank

    out_dir = OUT_ROOT / a.setting
    out_dir.mkdir(parents=True, exist_ok=True)
    qa_rows, _ = load_pass_v2_sampled(cfg.QA_DIR, cfg.SAMPLE_PER_LEVEL)
    if a.mode == "valsweep":  # held-out questions: passed questions not used in the main experiment
        used = {qid_of(q) for q in qa_rows}
        allq = []
        for lv in [1, 2, 3, 4]:
            for line in open(Path(cfg.QA_DIR) / f"level{lv}.pass.jsonl"):
                q = json.loads(line)
                if not q.get("skip"):
                    allq.append(q)
        qa_rows = [q for q in allq if qid_of(q) not in used]
    it = qa_rows[: a.max_q] if a.max_q else qa_rows
    print(f"[{a.mode}/{a.setting}] {len(it)} questions")

    res = _build_resources()
    embedder, reranker, resolve = res["embedder"], res["reranker"], res["resolve_corpus"]
    exp_idx = {}

    def eidx(target):
        if target not in exp_idx:
            exp_idx[target] = build_expansion_index(resolve(target)[0])
        return exp_idx[target]

    rows = []

    def add(q, tag, cands, sec, extra=None):
        m = score(q, cands, eidx(tag["target"]))
        for k, v in m.items():
            r = {**tag, "qid": qid_of(q), "level": int(q.get("level", -1)), "K": k, "ctx": CTX, "sec": sec, **v,
                 "top_doc_ids": [c.get("doc_id", "") for c in cands[:k]],
                 "top_chunk_ids": [c.get("chunk_id", "") for c in cands[:k]],
                 "l4_mode": (q.get("notes") or "").replace("l4_mode=", "") if int(q.get("level", 0)) == 4 else ""}
            if extra:
                r.update(extra)
            rows.append(r)

    def qembs():
        if a.mode in ("valsweep",):
            return {qid_of(q): e for q, e in zip(it, embedder.encode([q["query"] for q in it], batch_size=cfg.QUERY_EMBED_BATCH_SIZE,
                                                                       max_length=cfg.QUERY_MAX_LENGTH, show_pbar=True))}
        e = try_load_query_embeddings(run_id_from_config(), it, qid_of)
        if e is None:
            e = embedder.encode([q["query"] for q in it], batch_size=cfg.QUERY_EMBED_BATCH_SIZE,
                                max_length=cfg.QUERY_MAX_LENGTH, show_pbar=True)
        return {qid_of(q): v for q, v in zip(it, e)}

    t_all = time.time()
    if a.mode == "rescore":
        rec = pd.read_parquet(RES / a.run / "records.parquet",
                              columns=["corpus", "rerank", "K", "ctx_expansion", "qid", "top_k_chunk_ids", "top_k_doc_ids"])
        rec = rec[(rec.ctx_expansion == 0) & (rec.K == 30)]
        keep = {("cleaned_full", "rerank"): ("FDR/CFT", "cleaned_full"), ("contents_all", "rerank"): ("FDR/SDC", "contents_all"),
                ("method2[contents_all]", "s1=rerank|s2=rerank"): ("HTSR", "contents_all"),
                ("method2[contents_all]", "s1=none|s2=rerank"): ("HTSR s2 only", "contents_all"),
                ("method4[contents_all]", "rerank"): ("LAR", "contents_all"),
                ("method5[contents_all]", "default"): ("Oracle/SDC", "contents_all"),
                ("method5[cleaned_full]", "default"): ("Oracle/CFT", "cleaned_full")}
        if a.all_combos:
            keep.update({("cleaned_full", "none"): ("FDR/CFT (no rerank)", "cleaned_full"),
                         ("contents_all", "none"): ("FDR/SDC (no rerank)", "contents_all"),
                         ("method2[contents_all]", "s1=none|s2=none"): ("HTSR no rerank", "contents_all"),
                         ("method2[contents_all]", "s1=rerank|s2=none"): ("HTSR s1 only", "contents_all"),
                         ("method4[contents_all]", "none"): ("LAR (no rerank)", "contents_all")})
        qmap = {qid_of(q): q for q in it}
        for (corp, rr), (name, target) in keep.items():
            sub = rec[(rec.corpus == corp) & (rec.rerank == rr)].drop_duplicates("qid")
            if sub.empty:
                print("missing:", name); continue
            rows_t = resolve(target)[0]
            c2r = {r.get("chunk_id"): r for r in rows_t}
            for _, r in tqdm(sub.iterrows(), total=len(sub), desc=name):
                q = qmap.get(r.qid)
                if q is None:
                    continue
                cands = [{"chunk_id": c, "doc_id": d, "text": (c2r.get(c) or {}).get("text", "")}
                         for c, d in zip(list(r.top_k_chunk_ids), list(r.top_k_doc_ids))]
                add(q, {"method": name, "target": target}, cands, float("nan"))
        name = f"v4_rescore_{a.run}" + ("_all" if a.all_combos else "")

    elif a.mode == "rmr":
        target = "contents_all"
        summ = res["corpus_summ_kp"]
        docs = {}
        for r in summ:
            d = r.get("doc_id")
            if d and d not in docs:
                docs[d] = (r.get("company", "") or "", (r.get("ticker", "") or "").strip(), r.get("year", ""))
        SUFFIX = r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|the|n\.?v|s\.?a|lp|llc|class [a-c])\b"
        norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", re.sub(r"/\s*[a-z]{1,4}/?", " ", s.lower()))).strip()
        core = lambda s: re.sub(r"\s+", " ", re.sub(SUFFIX, " ", norm(s))).strip()
        comp_keys = {}
        for d, (c, t, y) in docs.items():
            comp_keys.setdefault(core(c), set()).add(t)
        # Use the first word of a company name as an alias if it is unique, at least 4 characters and not generic (e.g. "Costco's")
        GENERIC = {"american", "international", "general", "united", "first", "global", "national", "data", "micro",
                   "advanced", "applied", "analog", "electronic", "texas", "pacific", "digital", "intuitive"}
        from collections import Counter
        first = Counter(ck.split()[0] for ck in comp_keys if ck)
        alias = {ck: ck.split()[0] for ck in comp_keys if ck and first[ck.split()[0]] == 1
                 and len(ck.split()[0]) >= 4 and ck.split()[0] not in GENERIC}
        rows_t, embs_t, _, doc2idx = resolve(target)
        qe = qembs()
        n_parse = {"comp_ok": 0, "year_ok": 0, "n": 0}
        for q in tqdm(it, desc="RMR"):
            t0 = time.time()
            ql, qn = q["query"], " " + norm(q["query"]) + " "
            comps = set()
            for ck, tks in comp_keys.items():
                if ck and (f" {ck} " in qn or (ck in alias and f" {alias[ck]} " in qn)):
                    comps.add(ck)
                for t in tks:
                    if t and len(t) >= 2 and re.search(rf"(?<![A-Za-z]){re.escape(t)}(?![A-Za-z])", ql):
                        comps.add(ck)
            years = {int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", ql)}
            sel = [d for d, (c, t, y) in docs.items() if core(c) in comps]
            exact = [d for d in sel if str(docs[d][2]).isdigit() and int(docs[d][2]) in years]
            # Per company: the filing(s) of the matching year if any, otherwise all of its filings
            chosen = set()
            for ck in comps:
                ex = [d for d in exact if core(docs[d][0]) == ck]
                chosen.update(ex or [d for d in sel if core(docs[d][0]) == ck])
            idx = [i for d in chosen for i in doc2idx.get(d, [])]
            qv = np.asarray(qe[qid_of(q)], dtype=np.float32).reshape(-1)
            if idx:
                idx = np.asarray(idx, dtype=np.int64)
                sc = np.asarray(embs_t[idx], dtype=np.float32) @ qv
                order = np.argsort(-sc)[: max(max(K_LIST), cfg.RERANK_TOPN)]
                cands = [{"doc_id": rows_t[int(i)].get("doc_id"), "chunk_id": rows_t[int(i)].get("chunk_id"),
                          "text": rows_t[int(i)].get("text"), "meta": rows_t[int(i)], "score_dense": float(s)}
                         for i, s in zip(idx[order], sc[order])]
            else:  # no company found: search the whole SDC, as LAR does
                cands = retrieve_dense_topn(ql, corpus_rows=rows_t, faiss_index=resolve(target)[2], embedder=embedder,
                                            topN=max(max(K_LIST), cfg.RERANK_TOPN), q_emb_vec=qv.reshape(1, -1))
            cands = apply_rerank(ql, cands, reranker)
            sec = time.time() - t0
            gold_c = {core(q.get("doc_company", ""))} | ({core(q["doc2_company"])} if q.get("doc2_company") else set())
            gold_y = {int(q["doc_year"])} | ({int(q["doc2_year"])} if q.get("doc2_year") else set())
            n_parse["n"] += 1; n_parse["comp_ok"] += comps == gold_c; n_parse["year_ok"] += years >= gold_y
            add(q, {"method": "RMR", "target": target}, cands, sec,
                {"rmr_companies": json.dumps(sorted(comps)), "rmr_years": json.dumps(sorted(years)), "rmr_n_docs": len(chosen),
                 "rmr_comp_exact": float(comps == gold_c), "rmr_year_ok": float(years >= gold_y)})
        print("parse:", n_parse)
        name = "v4_rmr"

    elif a.mode == "bm25":
        import bm25s
        qe = qembs()
        for target, lab in [("cleaned_full", "CFT"), ("contents_all", "SDC")]:
            rows_t, embs_t, idx_t, _ = resolve(target)
            t0 = time.time()
            ret = bm25s.BM25()
            ret.index(bm25s.tokenize([r.get("text", "") or "" for r in rows_t], stopwords="en", show_progress=False), show_progress=False)
            print(f"BM25 index {target}: {len(rows_t)} chunks, {time.time()-t0:.0f}s")
            N = cfg.RERANK_TOPN
            for q in tqdm(it, desc=f"BM25/{lab}"):
                t0 = time.time()
                ids, scs = ret.retrieve(bm25s.tokenize([q["query"]], stopwords="en", show_progress=False), k=N, show_progress=False)
                t_b = time.time() - t0
                bm = [int(i) for i in ids[0]]
                mk = lambda i, s: {"doc_id": rows_t[i].get("doc_id"), "chunk_id": rows_t[i].get("chunk_id"),
                                   "text": rows_t[i].get("text"), "meta": rows_t[i], "score_dense": float(s)}
                c_bm = [mk(i, s) for i, s in zip(bm, scs[0])]
                t1 = time.time(); c1 = apply_rerank(q["query"], [dict(c) for c in c_bm], reranker); t2 = time.time()
                add(q, {"method": f"BM25/{lab}", "target": target}, c1, t_b + (t2 - t1))
                add(q, {"method": f"BM25/{lab} (no rerank)", "target": target}, c_bm, t_b)
                # Hybrid: fuse dense top-N and BM25 top-N with RRF (k=60), keep top N -> rerank
                t3 = time.time()
                dn = retrieve_dense_topn(q["query"], corpus_rows=rows_t, faiss_index=idx_t, embedder=embedder, topN=N,
                                         q_emb_vec=np.asarray(qe[qid_of(q)], dtype=np.float32).reshape(1, -1))
                rrf = {}
                for rank, c in enumerate(dn):
                    rrf.setdefault(c["chunk_id"], [0.0, c])[0] += 1 / (60 + rank + 1)
                for rank, c in enumerate(c_bm):
                    rrf.setdefault(c["chunk_id"], [0.0, c])[0] += 1 / (60 + rank + 1)
                hy = [c for _, c in sorted(rrf.values(), key=lambda x: -x[0])][:N]
                hy = apply_rerank(q["query"], [dict(c) for c in hy], reranker)
                add(q, {"method": f"Hybrid/{lab}", "target": target}, hy, t_b + time.time() - t3)
            pd.DataFrame(rows).to_parquet(out_dir / "v4_bm25.partial.parquet")
        name = "v4_bm25"

    elif a.mode == "lar":  # same settings as extra_eval.py lar, plus chunk ids and source-aware metrics
        from src.method import retrieve_method4
        from extra_eval import LAR_MODEL
        target = "contents_all"
        qe = qembs()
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
                    llm_model=LAR_MODEL, q_emb_vec=np.asarray(qe[qid_of(q)], dtype=np.float32).reshape(1, -1), stage_info=si)
                sec = time.time() - t0
                if not si.get("llm_error"):
                    break
                time.sleep(5 * (attempt + 1))
            add(q, {"method": "LAR", "target": target, "llm_model": LAR_MODEL}, c, sec,
                {"llm_error": str(si.get("llm_error", "")), "llm_response": str(si.get("llm_response", ""))})
        name = "v4_lar"

    else:  # valsweep / htsrcap
        target = "contents_all"
        qe = qembs()
        caps = [20, 40, 60] if a.mode == "valsweep" else [a.cap]
        for cap in caps:
            for q in tqdm(it, desc=f"HTSR cap={cap}"):
                si = {}
                t0 = time.time()
                c = retrieve_method2_hier(
                    q["query"], embedder=embedder, reranker=reranker, corpus_summ_kp=res["corpus_summ_kp"],
                    index_summ_kp=res["index_summ_kp"], resolve_target_corpus=resolve, top_summ_chunks=100,
                    use_rerank_stage1=True, rerank_topn_stage1=cfg.M2_RR_TOPN_S1, top_docs=cap,
                    target_corpus_name=target, topk=max(K_LIST), use_rerank_stage2=True,
                    rerank_topn_stage2=cfg.M2_RR_TOPN_S2, fallback_to_global=True,
                    q_emb_vec=np.asarray(qe[qid_of(q)], dtype=np.float32).reshape(1, -1), stage_info=si)
                sec = time.time() - t0
                gold = set(q.get("relevant_doc_ids") or [])
                s1 = list(si.get("s1_doc_candidates", []))
                add(q, {"method": f"HTSR cap{cap}", "target": target, "docs": cap}, c, sec,
                    {"n_s1_docs": len(s1), "s1_gold_all": float(bool(gold) and gold.issubset(set(s1)))})
            pd.DataFrame(rows).to_parquet(out_dir / f"v4_{a.mode}.partial.parquet")
        name = f"v4_{a.mode}" + (f"{a.cap}" if a.mode == "htsrcap" else "")

    if a.max_q:
        name += f".max{a.max_q}"
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / f"{name}.parquet")
    (out_dir / f"{name}.meta.json").write_text(json.dumps(
        {"setting": a.setting, "mode": a.mode, "run": a.run, "n_q": len(it), "total_sec": round(time.time() - t_all, 1),
         "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False, indent=1))
    m = df[df.K == 10].groupby("method")[["DR", "SEH", "SEH_sa", "EC", "EC_sa", "sec"]].mean()
    print((m * [100, 100, 100, 100, 100, 1]).round(2))
    print("saved:", out_dir / f"{name}.parquet")


if __name__ == "__main__":
    main()
