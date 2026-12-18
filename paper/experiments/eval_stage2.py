"""Additional retrieval evaluations reported in the paper (stage 2): matched metadata routing,
HTSR configuration, and the independent question set.

Output: OUT_ROOT/<setting>/v5_<mode>.parquet (OUT_ROOT = results/paper/).

mode
  matched   Metadata routing compared under identical conditions. Company candidates = the full
            company dictionary (105 filing companies); multiple companies and years allowed; the same
            company-year pairing rule, the same fallback (dense search over the whole corpus), and the
            same embedder and reranker. Only the extractor differs: RMR-M (rules) vs LAR-M (LLM,
            gemini-3.1-flash-lite-preview). Both SDC and CFT are searched -> RMR-M/SDC, RMR-M/CFT,
            LAR-M/SDC, LAR-M/CFT. The RMR of eval_stage1.py (all company x year combinations) is
            also run on CFT -> RMR/CFT.
  htsr      HTSR filing cap (--cap) and stage-1 reranking (--s1 on|off). With --val, the 431 held-out
            questions; otherwise the 799 main-experiment questions.
  indep     All methods on the independent question set (independent_qa.jsonl, built by build_indep.py).

Pairing rule (shared): companies c1..cm and years y1..yn are taken from the question in order of
first appearance.
  m = 1      -> (c1, y) for every y (all filings of c1 if no year is given)
  n <= 1     -> (ci, y1) for every i
  m = n >= 2 -> (ci, yi) paired in order
  otherwise  -> all combinations
  If a (company, year) filing does not exist, all filings of that company are used. If no company is
  found, the whole corpus is searched.
For LAR-M the LLM outputs the list of [company, year] pairs directly; the same selection function is used.

  python paper/experiments/eval_stage2.py matched --setting sllm_local
  python paper/experiments/eval_stage2.py htsr --setting sllm_local --cap 20 --s1 off --val
"""
import argparse, json, re, sys, time
from collections import Counter
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extra_eval import SETTINGS, OUT_ROOT, load_config, LAR_MODEL  # noqa: E402

K_LIST = [1, 3, 5, 10, 30]
CTX = 5000
INDEP = Path(__file__).resolve().parents[1] / "independent" / "independent_qa.jsonl"

SUFFIX = r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|the|n\.?v|s\.?a|lp|llc|class [a-c])\b"
GENERIC = {"american", "international", "general", "united", "first", "global", "national", "data", "micro",
           "advanced", "applied", "analog", "electronic", "texas", "pacific", "digital", "intuitive"}


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", re.sub(r"/\s*[a-z]{1,4}/?", " ", (s or "").lower()))).strip()


def core(s):
    return re.sub(r"\s+", " ", re.sub(SUFFIX, " ", norm(s))).strip()


class Dictionary:
    """Company dictionary built from filing metadata (summaries_kp); same keys as RMR in eval_stage1.py."""

    def __init__(self, summ_rows):
        self.docs = {}
        for r in summ_rows:
            d = r.get("doc_id")
            if d and d not in self.docs:
                self.docs[d] = (r.get("company", "") or "", (r.get("ticker", "") or "").strip(), r.get("year", ""))
        self.keys = {}
        self.display = {}
        for d, (c, t, y) in self.docs.items():
            ck = core(c)
            self.keys.setdefault(ck, set()).add(t)
            self.display.setdefault(ck, c)
        first = Counter(ck.split()[0] for ck in self.keys if ck)
        self.alias = {ck: ck.split()[0] for ck in self.keys if ck and first[ck.split()[0]] == 1
                      and len(ck.split()[0]) >= 4 and ck.split()[0] not in GENERIC}
        self.by_comp = {}
        for d, (c, t, y) in self.docs.items():
            self.by_comp.setdefault(core(c), []).append(d)

    def rule_extract(self, q):
        """Companies (by first position) and years (in order); the RMR matching rule of eval_stage1.py plus positions."""
        qn = " " + norm(q) + " "
        pos = {}
        for ck, tks in self.keys.items():
            if not ck:
                continue
            for pat in [f" {ck} "] + ([f" {self.alias[ck]} "] if ck in self.alias else []):
                i = qn.find(pat)
                if i >= 0:
                    pos[ck] = min(pos.get(ck, 10 ** 9), i)
            for t in tks:
                if t and len(t) >= 2:
                    m = re.search(rf"(?<![A-Za-z]){re.escape(t)}(?![A-Za-z])", q)
                    if m:
                        pos[ck] = min(pos.get(ck, 10 ** 9), m.start())
        comps = [c for c, _ in sorted(pos.items(), key=lambda x: x[1])]
        years = []
        for y in re.findall(r"\b((?:19|20)\d{2})\b", q):
            if int(y) not in years:
                years.append(int(y))
        return comps, years

    @staticmethod
    def pair(comps, years):
        if not comps:
            return []
        if len(comps) == 1:
            return [(comps[0], y) for y in years] or [(comps[0], None)]
        if len(years) <= 1:
            return [(c, years[0] if years else None) for c in comps]
        if len(comps) == len(years):
            return list(zip(comps, years))
        return [(c, y) for c in comps for y in years]

    def select(self, pairs):
        chosen = []
        for ck, y in pairs:
            alld = self.by_comp.get(ck, [])
            ex = [d for d in alld if y is not None and str(self.docs[d][2]).isdigit() and int(self.docs[d][2]) == y]
            for d in (ex or alld):
                if d not in chosen:
                    chosen.append(d)
        return chosen

    def llm_lines(self):
        return sorted(f"{self.display[ck]} ({'/'.join(sorted(t for t in tks if t))})" for ck, tks in self.keys.items() if ck)

    def line2key(self):
        return {f"{self.display[ck]} ({'/'.join(sorted(t for t in tks if t))})": ck for ck, tks in self.keys.items() if ck}


LARM_PROMPT = """You map a question about SEC 10-K filings to the filings it needs.

Question:
{q}

Companies (use the strings exactly as shown):
{companies}

List every (company, fiscal year) pair the question refers to. A question that compares two companies, or two years of one company, has two pairs; pair each company with the year the question associates with it. Use null for the year if the question gives none. If no listed company matches, return [].

Output JSON only: a list of [company string, year or null] pairs, e.g. [["Apple Inc. (AAPL)", 2023]] or [["A Corp (AAA)", 2022], ["B Inc (BBB)", 2023]]."""


def larm_call(q, lines, cache):
    if q in cache:
        return cache[q]
    import os
    from google import genai
    from google.genai import types
    cl = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    cfg = types.GenerateContentConfig(temperature=0.0, max_output_tokens=256, response_mime_type="application/json")
    prompt = LARM_PROMPT.format(q=q, companies="\n".join(lines))
    out = {"text": "", "sec": 0.0, "in_tok": None, "out_tok": None, "error": ""}
    for attempt in range(6):
        try:
            t0 = time.time()
            r = cl.models.generate_content(model=LAR_MODEL, contents=prompt, config=cfg)
            u = getattr(r, "usage_metadata", None)
            out = {"text": (r.text or "").strip(), "sec": time.time() - t0, "in_tok": getattr(u, "prompt_token_count", None),
                   "out_tok": getattr(u, "candidates_token_count", None), "error": ""}
            break
        except Exception as e:  # noqa: BLE001
            out["error"] = str(e)[:200]
            time.sleep(min(60, 5 * 2 ** attempt))
    cache[q] = out
    return out


def larm_parse(text, l2k):
    try:
        arr = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()))
    except Exception:  # noqa: BLE001
        return []
    pairs = []
    for it in arr if isinstance(arr, list) else []:
        if not isinstance(it, (list, tuple)) or not it:
            continue
        name = str(it[0]).strip()
        ck = l2k.get(name) or next((k for l, k in l2k.items() if l.lower() == name.lower()), None) \
            or next((k for l, k in l2k.items() if core(name) and core(name) == k), None)
        if not ck:
            continue
        y = it[1] if len(it) > 1 else None
        try:
            y = int(y) if y is not None else None
        except (TypeError, ValueError):
            y = None
        if (ck, y) not in pairs:
            pairs.append((ck, y))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["matched", "htsr", "indep"])
    ap.add_argument("--setting", default="sllm_local", choices=list(SETTINGS))
    ap.add_argument("--cap", type=int, default=20)
    ap.add_argument("--s1", default="on", choices=["on", "off"])
    ap.add_argument("--val", action="store_true")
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
    from src.method import retrieve_method2_hier, retrieve_dense_topn, apply_rerank, retrieve_method4
    from eval_stage1 import score

    out_dir = OUT_ROOT / a.setting
    out_dir.mkdir(parents=True, exist_ok=True)
    qa_rows, _ = load_pass_v2_sampled(cfg.QA_DIR, cfg.SAMPLE_PER_LEVEL)
    if a.val:
        used = {qid_of(q) for q in qa_rows}
        allq = [json.loads(l) for lv in [1, 2, 3, 4] for l in open(Path(cfg.QA_DIR) / f"level{lv}.pass.jsonl")]
        qa_rows = [q for q in allq if not q.get("skip") and qid_of(q) not in used]
    if a.mode == "indep":
        qa_rows = [json.loads(l) for l in open(INDEP)]
    it = qa_rows[: a.max_q] if a.max_q else qa_rows
    print(f"[{a.mode}/{a.setting}] {len(it)} questions", flush=True)

    res = _build_resources()
    embedder, reranker, resolve = res["embedder"], res["reranker"], res["resolve_corpus"]
    exp_idx, rows = {}, []

    def eidx(t):
        if t not in exp_idx:
            exp_idx[t] = build_expansion_index(resolve(t)[0])
        return exp_idx[t]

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

    if a.val or a.mode == "indep":
        E = embedder.encode([q["query"] for q in it], batch_size=cfg.QUERY_EMBED_BATCH_SIZE,
                            max_length=cfg.QUERY_MAX_LENGTH, show_pbar=True)
    else:
        E = try_load_query_embeddings(run_id_from_config(), it, qid_of)
        if E is None:
            E = embedder.encode([q["query"] for q in it], batch_size=cfg.QUERY_EMBED_BATCH_SIZE,
                                max_length=cfg.QUERY_MAX_LENGTH, show_pbar=True)
    qe = {qid_of(q): np.asarray(v, dtype=np.float32).reshape(-1) for q, v in zip(it, E)}
    N = max(max(K_LIST), cfg.RERANK_TOPN)
    D = Dictionary(res["corpus_summ_kp"])

    def filtered(q, chosen, target):
        rows_t, embs_t, idx_t, doc2idx = resolve(target)
        qv = qe[qid_of(q)]
        idx = [i for d in chosen for i in doc2idx.get(d, [])]
        if idx:
            idx = np.asarray(idx, dtype=np.int64)
            sc = np.asarray(embs_t[idx], dtype=np.float32) @ qv
            order = np.argsort(-sc)[:N]
            cands = [{"doc_id": rows_t[int(i)].get("doc_id"), "chunk_id": rows_t[int(i)].get("chunk_id"),
                      "text": rows_t[int(i)].get("text"), "meta": rows_t[int(i)], "score_dense": float(s)}
                     for i, s in zip(idx[order], sc[order])]
        else:
            cands = retrieve_dense_topn(q["query"], corpus_rows=rows_t, faiss_index=idx_t, embedder=embedder, topN=N,
                                        q_emb_vec=qv.reshape(1, -1))
        return apply_rerank(q["query"], cands, reranker)

    def gold_pairs(q):
        g = {(core(q.get("doc_company", "")), int(q["doc_year"]))} if q.get("doc_year") else set()
        if q.get("doc2_company"):
            g.add((core(q["doc2_company"]), int(q["doc2_year"])))
        return g

    t_all = time.time()
    tag = "val" if a.val else ("indep" if a.mode == "indep" else "bench")
    if a.mode in ("matched", "indep"):
        cache_p = out_dir / "v5_larm_cache.json"
        cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
        lines, l2k = D.llm_lines(), D.line2key()
        for q in tqdm(it, desc="matched"):
            ql = q["query"]
            # rule-based extraction
            t0 = time.time()
            comps, years = D.rule_extract(ql)
            pr_rule = D.pair(comps, years)
            ch_rule = D.select(pr_rule)
            t_rule = time.time() - t0
            # RMR selection of eval_stage1.py (all combinations)
            ch_v4 = D.select([(c, y) for c in comps for y in years] or [(c, None) for c in comps])
            # LLM extraction
            lr = larm_call(ql, lines, cache)
            pr_llm = larm_parse(lr["text"], l2k)
            ch_llm = D.select(pr_llm)
            gp = gold_pairs(q)
            gold = set(q.get("relevant_doc_ids") or [])
            for name, ch, t_ext, prs in [("RMR-M", ch_rule, t_rule, pr_rule), ("LAR-M", ch_llm, lr["sec"], pr_llm),
                                          ("RMR", ch_v4, t_rule, None)]:
                for target, lab in [("contents_all", "SDC"), ("cleaned_full", "CFT")]:
                    if name == "RMR" and target == "contents_all" and a.mode == "matched":
                        continue  # RMR/SDC is already in v4_rmr.parquet
                    t1 = time.time()
                    c = filtered(q, ch, target)
                    sec = t_ext + time.time() - t1
                    ex = {"n_docs": len(ch), "gold_in_sel": float(bool(gold) and gold.issubset(set(ch))),
                          "pairs": json.dumps(prs) if prs is not None else ""}
                    if prs is not None:
                        ex["pairs_exact"] = float(set((c_, y_) for c_, y_ in prs) == gp)
                    if name == "LAR-M":
                        ex.update({"llm_text": lr["text"], "llm_error": lr["error"], "llm_sec": lr["sec"],
                                   "llm_in_tok": lr["in_tok"], "llm_out_tok": lr["out_tok"]})
                    add(q, {"method": f"{name}/{lab}", "target": target, "split": tag}, c, sec, ex)
            if len(cache) % 25 == 0:
                cache_p.write_text(json.dumps(cache))
        cache_p.write_text(json.dumps(cache))
        if a.mode == "indep":
            # remaining methods: FDR, BM25, Hybrid (CFT/SDC), HTSR (selected configuration), LAR, Oracle
            import bm25s
            cap, s1 = a.cap, a.s1 == "on"
            for target, lab in [("cleaned_full", "CFT"), ("contents_all", "SDC")]:
                rows_t, embs_t, idx_t, doc2idx = resolve(target)
                ret = bm25s.BM25()
                ret.index(bm25s.tokenize([r.get("text", "") or "" for r in rows_t], stopwords="en", show_progress=False),
                          show_progress=False)
                for q in tqdm(it, desc=f"flat/{lab}"):
                    qv = qe[qid_of(q)].reshape(1, -1)
                    t0 = time.time()
                    dn = retrieve_dense_topn(q["query"], corpus_rows=rows_t, faiss_index=idx_t, embedder=embedder, topN=N, q_emb_vec=qv)
                    add(q, {"method": f"FDR/{lab}", "target": target, "split": tag},
                        apply_rerank(q["query"], [dict(c) for c in dn], reranker), time.time() - t0)
                    t0 = time.time()
                    ids, scs = ret.retrieve(bm25s.tokenize([q["query"]], stopwords="en", show_progress=False), k=N, show_progress=False)
                    bm = [{"doc_id": rows_t[int(i)].get("doc_id"), "chunk_id": rows_t[int(i)].get("chunk_id"),
                           "text": rows_t[int(i)].get("text"), "meta": rows_t[int(i)], "score_dense": float(s)} for i, s in zip(ids[0], scs[0])]
                    add(q, {"method": f"BM25/{lab}", "target": target, "split": tag},
                        apply_rerank(q["query"], [dict(c) for c in bm], reranker), time.time() - t0)
                    rrf = {}
                    for rank, c in enumerate(dn):
                        rrf.setdefault(c["chunk_id"], [0.0, c])[0] += 1 / (60 + rank + 1)
                    for rank, c in enumerate(bm):
                        rrf.setdefault(c["chunk_id"], [0.0, c])[0] += 1 / (60 + rank + 1)
                    hy = [c for _, c in sorted(rrf.values(), key=lambda x: -x[0])][:N]
                    add(q, {"method": f"Hybrid/{lab}", "target": target, "split": tag},
                        apply_rerank(q["query"], [dict(c) for c in hy], reranker), float("nan"))
                    # Oracle: gold filings only
                    add(q, {"method": f"Oracle/{lab}", "target": target, "split": tag},
                        filtered(q, list(q.get("relevant_doc_ids") or []), target), float("nan"))
            for q in tqdm(it, desc="HTSR/LAR"):
                qv = qe[qid_of(q)].reshape(1, -1)
                t0 = time.time()
                c = retrieve_method2_hier(
                    q["query"], embedder=embedder, reranker=reranker, corpus_summ_kp=res["corpus_summ_kp"],
                    index_summ_kp=res["index_summ_kp"], resolve_target_corpus=resolve, top_summ_chunks=100,
                    use_rerank_stage1=s1, rerank_topn_stage1=cfg.M2_RR_TOPN_S1, top_docs=cap,
                    target_corpus_name="contents_all", topk=max(K_LIST), use_rerank_stage2=True,
                    rerank_topn_stage2=cfg.M2_RR_TOPN_S2, fallback_to_global=True, q_emb_vec=qv, stage_info={})
                add(q, {"method": "HTSR", "target": "contents_all", "split": tag}, c, time.time() - t0)
                si = {}
                t0 = time.time()
                c = retrieve_method4(
                    q["query"], embedder=embedder, reranker=reranker, corpus_summ_kp=res["corpus_summ_kp"],
                    index_summ_kp=res["index_summ_kp"], resolve_target_corpus=resolve,
                    top_summ_chunks=cfg.M4_TOP_SUMM_CHUNKS, target_corpus_name="contents_all", topk=max(K_LIST),
                    use_rerank=True, rerank_topn=cfg.RERANK_TOPN, llm_url=cfg.M4_LLM_URL,
                    llm_temperature=cfg.M4_LLM_TEMPERATURE, llm_timeout=120, llm_model=LAR_MODEL, q_emb_vec=qv, stage_info=si)
                add(q, {"method": "LAR", "target": "contents_all", "split": tag}, c, time.time() - t0,
                    {"llm_text": str(si.get("llm_response", "")), "llm_error": str(si.get("llm_error", ""))})
        name = f"v5_{a.mode}"
    else:  # htsr
        s1 = a.s1 == "on"
        for q in tqdm(it, desc=f"HTSR cap={a.cap} s1={a.s1}"):
            si = {}
            t0 = time.time()
            c = retrieve_method2_hier(
                q["query"], embedder=embedder, reranker=reranker, corpus_summ_kp=res["corpus_summ_kp"],
                index_summ_kp=res["index_summ_kp"], resolve_target_corpus=resolve, top_summ_chunks=100,
                use_rerank_stage1=s1, rerank_topn_stage1=cfg.M2_RR_TOPN_S1, top_docs=a.cap,
                target_corpus_name="contents_all", topk=max(K_LIST), use_rerank_stage2=True,
                rerank_topn_stage2=cfg.M2_RR_TOPN_S2, fallback_to_global=True,
                q_emb_vec=qe[qid_of(q)].reshape(1, -1), stage_info=si)
            sec = time.time() - t0
            gold = set(q.get("relevant_doc_ids") or [])
            s1d = list(si.get("s1_doc_candidates", []))
            add(q, {"method": f"HTSR cap{a.cap} s1{a.s1}", "target": "contents_all", "split": tag, "docs": a.cap, "s1": a.s1},
                c, sec, {"n_s1_docs": len(s1d), "s1_gold_all": float(bool(gold) and gold.issubset(set(s1d)))})
        name = f"v5_htsr_cap{a.cap}_s1{a.s1}_{tag}"
    if a.max_q:
        name += f".max{a.max_q}"
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / f"{name}.parquet")
    (out_dir / f"{name}.meta.json").write_text(json.dumps(
        {"setting": a.setting, "mode": a.mode, "args": vars(a), "n_q": len(it), "total_sec": round(time.time() - t_all, 1),
         "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False, indent=1))
    m = df[df.K == 10].groupby("method")[["DR", "SEH_sa", "EC_sa", "sec"]].mean()
    print((m * [100, 100, 100, 1]).round(2))
    print("saved:", out_dir / f"{name}.parquet")


if __name__ == "__main__":
    main()
