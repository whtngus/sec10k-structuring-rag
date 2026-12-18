"""Audit of the evidence objects whose source filing is not fixed by the archived generation contexts ("free"
objects, about 11%), and a source-confirmed sensitivity analysis of SEH / EC (sLLM/Local benchmark, K = 10).

Step 1 (cause of each free object), in this order:
  single   - the question has one gold filing, so the fallback (any gold filing) is already that filing;
  format   - the anchor occurs in a context under a lenient comparison (case and non-alphanumerics ignored), i.e. the
             strict matcher (evidence.py) rejects a formatting variant; source = that context's filing;
  unique   - not in either context, but present (strict matcher) in exactly one gold filing's full CFT text; source =
             that filing (context excerpt did not contain it);
  multi    - present in several gold filings' full text: the source cannot be fixed (ambiguous);
  absent   - in no gold filing's full text under the strict matcher (paraphrase or normalisation residue).
Step 2 (scores), three definitions:
  fallback  - the reported metric (free objects may be recovered from any gold filing);
  recovered - free objects reassigned to the filing found in step 1 (single, format, unique); multi/absent dropped;
  confirmed - only objects whose source is fixed by the contexts; every free object dropped.
  Questions with no object left are excluded from that variant (n reported).
  Benchmark records in EXCLUDED_QIDS are left out (Note S5).
  python paper/experiments/free_audit.py
Output: results/paper/sllm_local/v6_free_audit.json, v6_strict_scores.parquet
"""
import glob, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from extra_eval import OUT_ROOT, load_config  # noqa: E402
from evidence import M, normalize, evidence_objects, _scaled_values, corpus_path, EXCLUDED_QIDS  # noqa: E402
from rescore import load_qas, CACHE, CTX  # noqa: E402

FILES = {"v4_rescore_bbffbb07ff1831d8": ["FDR/CFT", "FDR/SDC", "HTSR", "LAR", "Oracle/SDC", "Oracle/CFT"],
         "v4_bm25": ["BM25/CFT", "Hybrid/CFT"], "v4_rmr": ["RMR"], "v5_htsr_cap20_s1off_bench": ["HTSR cap20 s1off"],
         "v5_matched": ["RMR/CFT", "LAR-M/SDC", "RMR-M/SDC", "LAR-M/CFT", "RMR-M/CFT"]}
lenient = lambda s: re.sub(r"[^0-9a-z]+", "", s.lower())


def main():
    import pandas as pd
    load_config("sllm_local")
    from src.evaluation.metrics import build_expansion_index, _build_expanded_parts
    qas = {k: v for k, v in load_qas("sllm_local").items() if v[1] in ("bench", "val") and k not in EXCLUDED_QIDS}  # 798 benchmark questions
    corp, eidx, full = {}, {}, defaultdict(list)
    for name in ["cleaned_full", "contents_all"]:
        rows = [json.loads(l) for l in open(corpus_path(name, CACHE))]
        corp[name] = {r["chunk_id"]: r for r in rows}
        eidx[name] = build_expansion_index(rows)
        if name == "cleaned_full":
            for r in rows:
                full[r.get("doc_id")].append(r.get("text", ""))
    nfull = {}

    def ftext(d):
        if d not in nfull:
            nt = normalize("\n".join(full.get(d, [])))
            nfull[d] = (nt, _scaled_values(nt))
        return nfull[d]

    # ---- step 1
    audit, cause, assign = {}, Counter(), {}
    by_split = defaultdict(Counter)
    for qid, (q, sp) in qas.items():
        ob, gold = evidence_objects(q, archive_tags_only=True)  # as tagged in the archive
        ctx = q.get("contexts") or {}
        acc = [(q.get("doc") or {}).get("accession") or (gold[0] if gold else None),
               (q.get("doc2") or {}).get("accession") or (gold[1] if len(gold) > 1 else None)]
        lctx = {acc[i]: lenient(ctx.get(k, "")) for i, k in enumerate(["DOC1", "DOC2"]) if acc[i] and ctx.get(k)}
        new = []
        for f, a in ob:
            if f is not None:
                new.append((f, a, "context")); continue
            if len(gold) == 1:
                c, src = "single", gold[0]
            else:
                hit_l = [d for d, t in lctx.items() if lenient(a) and lenient(a) in t]
                if len(hit_l) == 1:
                    c, src = "format", hit_l[0]
                else:
                    hits = [g for g in gold if M.match_norm(a, *ftext(g))]
                    c, src = ({1: "unique"}.get(len(hits)) or ("multi" if hits else "absent")), (hits[0] if len(hits) == 1 else None)
            by_split[sp][c] += 1
            if sp == "bench":
                cause[(int(q["level"]), c)] += 1
            new.append((src, a, c))
        by_split[sp]["context"] += sum(1 for f, _ in ob if f is not None)
        assign[qid] = (new, gold)
    out = {"by_split": {s: dict(c) for s, c in by_split.items()},
           "bench_by_level": {f"L{l}": {c: n for (ll, c), n in cause.items() if ll == l} for l in [1, 2, 3, 4]}}
    print(json.dumps(out, indent=1), flush=True)

    # ---- step 2
    which = lambda cid: "contents_all" if "::cleaned::" not in cid else "cleaned_full"
    ncache = {}

    def ntext(cid):
        if cid not in ncache:
            t = which(cid); r = corp[t].get(cid) or {}
            l, m, rr = _build_expanded_parts({"chunk_id": cid, "doc_id": r.get("doc_id"), "text": r.get("text", "")}, CTX, eidx[t])
            nt = normalize("\n".join(p for p in [l[-CTX:], m, rr[:CTX]] if p))
            ncache[cid] = (nt, _scaled_values(nt))
        return ncache[cid]

    rows = []
    for stem, meths in FILES.items():
        df = pd.read_parquet(OUT_ROOT / "sllm_local" / f"{stem}.parquet")
        df = df[(df.K == 30) & df.method.isin(meths)].drop_duplicates(["method", "qid"])
        for _, r in df.iterrows():
            if r.qid not in assign or qas[r.qid][1] != "bench":
                continue
            new, gold = assign[r.qid]
            cids, dids = list(r.top_chunk_ids)[:10], list(r.top_doc_ids)[:10]
            res = {}
            for var in ["fallback", "recovered", "confirmed"]:
                objs = []
                for src, a, c in new:
                    if var == "fallback":
                        objs.append((src if c == "context" else None, a))
                    elif var == "recovered" and c in ("context", "single", "format", "unique"):
                        objs.append((src, a))
                    elif var == "confirmed" and c == "context":
                        objs.append((src, a))
                if not objs:
                    res[var] = (None, None); continue
                got = [any(((d == f) if f is not None else (d in gold)) and M.match_norm(a, *ntext(cid))
                           for cid, d in zip(cids, dids)) for f, a in objs]
                res[var] = (float(all(got)), sum(got) / len(got))
            rows.append({"method": r.method, "qid": r.qid, "level": int(qas[r.qid][0]["level"]),
                         **{f"SEH_{v}": res[v][0] for v in res}, **{f"EC_{v}": res[v][1] for v in res}})
    s = pd.DataFrame(rows)
    s.to_parquet(OUT_ROOT / "sllm_local" / "v6_strict_scores.parquet")
    summ = {}
    for m, g in s.groupby("method"):
        summ[m] = {v: {"n": int(g[f"SEH_{v}"].notna().sum()), "SEH": 100 * g[f"SEH_{v}"].mean(), "EC": 100 * g[f"EC_{v}"].mean()}
                   for v in ["fallback", "recovered", "confirmed"]}
    out["scores"] = summ
    (OUT_ROOT / "sllm_local" / "v6_free_audit.json").write_text(json.dumps(out, indent=1))
    print(pd.DataFrame({m: {f"{v}_{k}": round(x[v][k], 1) for v in x for k in ("n", "SEH", "EC")} for m, x in summ.items()}).T.to_string())


if __name__ == "__main__":
    main()
