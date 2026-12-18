"""Summarize one main-experiment run (records.parquet) for the paper: per-method scores, reranking
ablations, paired significance tests against FDR/CFT, per-level scores, error decomposition and the oracle.

  python paper/analysis/analyze_run.py <run_id> <name> [--per-level 200]
Output: paper/analysis/out/<name>.json (and a printed summary).
Operating point: K=10, ctx=5000. Methods: FDR=cleaned_full|rerank, FDR-SDC=contents_all|rerank,
HTSR=method2[contents_all]|s1=rerank|s2=rerank, LAR=method4[contents_all]|rerank, Oracle=method5[*]|default.
"""
import sys, json, argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import RESULTS_DIR  # noqa: E402

RES = RESULTS_DIR
OUT = Path(__file__).resolve().parent / "out"
METHODS = {
    "FDR/CFT": ("cleaned_full", "rerank"),
    "FDR/CFT (no rerank)": ("cleaned_full", "none"),
    "FDR/SDC": ("contents_all", "rerank"),
    "FDR/SDC (no rerank)": ("contents_all", "none"),
    "HTSR": ("method2[contents_all]", "s1=rerank|s2=rerank"),
    "HTSR s1 only": ("method2[contents_all]", "s1=rerank|s2=none"),
    "HTSR s2 only": ("method2[contents_all]", "s1=none|s2=rerank"),
    "HTSR no rerank": ("method2[contents_all]", "s1=none|s2=none"),
    "LAR": ("method4[contents_all]", "rerank"),
    "Oracle/SDC": ("method5[contents_all]", "default"),
    "Oracle/CFT": ("method5[cleaned_full]", "default"),
}
MET = {"SEH": "must_include_strict_hit", "EC": "must_include_hit_ratio", "DR": "doc_hit_strict"}


def gold_docs(run):
    qa = Path(json.loads((RES / run / "config.json").read_text())["QA_DIR"])
    g = {}
    for lv in range(1, 5):
        for line in open(qa / f"level{lv}.pass.jsonl"):
            r = json.loads(line)
            g[r.get("qid")] = list(r.get("relevant_doc_ids") or [])
    return g


def mcnemar(a, b):
    b01 = int(((a == 0) & (b == 1)).sum()); b10 = int(((a == 1) & (b == 0)).sum())
    p = 1.0 if b01 + b10 == 0 else binomtest(b01, b01 + b10, 0.5).pvalue
    return p, b01, b10


def boot(a, b, n=10000, seed=0):
    d = (b - a).values if hasattr(b, "values") else b - a
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("name")
    ap.add_argument("--per-level", type=int, default=None, help="use only the first N questions per level (e.g. 2,800 -> 200 per level)")
    ap.add_argument("--K", type=int, default=10); ap.add_argument("--ctx", type=int, default=5000)
    a = ap.parse_args()
    cols = ["corpus", "rerank", "K", "ctx_expansion", "level", "qid", *MET.values(), "s1_doc_candidates", "top_k_doc_ids"]
    df = pd.read_parquet(RES / a.run / "records.parquet", columns=None)
    df = df[[c for c in cols if c in df.columns]]
    d = df[(df.K == a.K) & (df.ctx_expansion == a.ctx)]
    if a.per_level:
        keep = []
        for lv, g in d[d.corpus == "cleaned_full"].drop_duplicates("qid").groupby("level", sort=True):
            n = a.per_level - (1 if (lv == 3 and a.per_level == 200) else 0)  # 799 = 200/200/199/200
            keep += list(g.qid)[:n]
        d = d[d.qid.isin(set(keep))]
    tab, per = {}, {}
    for name, (c, r) in METHODS.items():
        s = d[(d.corpus == c) & (d.rerank == r)].drop_duplicates("qid").set_index("qid").sort_index()
        if len(s) == 0:
            continue
        per[name] = s
        tab[name] = dict({m: round(100 * float(s[col].mean()), 2) for m, col in MET.items()}, n=int(len(s)))
    out = {"run": a.run, "K": a.K, "ctx": a.ctx, "per_level": a.per_level, "table": tab, "tests": {}, "levels": {}, "errors": {}}
    base = per["FDR/CFT"]
    for name in ["FDR/SDC", "HTSR", "LAR", "HTSR no rerank", "HTSR s1 only", "Oracle/SDC"]:
        if name not in per:
            continue
        x = per[name].reindex(base.index)
        t = {}
        for m in ["SEH", "DR"]:
            p, b01, b10 = mcnemar(base[MET[m]].values, x[MET[m]].values)
            t[m] = {"p": p, "gain_pp": round(100 * (x[MET[m]].mean() - base[MET[m]].mean()), 2), "wins": b01, "losses": b10}
        lo, hi = boot(base[MET["EC"]].values, x[MET["EC"]].values)
        t["EC"] = {"ci_pp": [round(100 * lo, 2), round(100 * hi, 2)], "gain_pp": round(100 * (x[MET["EC"]].mean() - base[MET["EC"]].mean()), 2)}
        out["tests"][f"{name} vs FDR/CFT"] = t
    for name in ["FDR/CFT", "FDR/SDC", "LAR", "HTSR", "Oracle/SDC"]:
        if name in per:
            out["levels"][name] = {int(lv): {m: round(100 * float(g[col].mean()), 1) for m, col in MET.items()}
                                   for lv, g in per[name].groupby("level")}
    # Error decomposition: DR miss (filing selection) / DR hit but SEH miss (evidence location) / SEH hit
    for name in ["FDR/CFT", "HTSR", "LAR"]:
        if name not in per:
            continue
        s = per[name]
        e = {"doc_miss": round(100 * float((s.doc_hit_strict == 0).mean()), 1),
             "doc_hit_evidence_miss": round(100 * float(((s.doc_hit_strict == 1) & (s.must_include_strict_hit == 0)).mean()), 1),
             "full_hit": round(100 * float((s.must_include_strict_hit == 1).mean()), 1)}
        if name == "HTSR" and "s1_doc_candidates" in s:
            gold = gold_docs(a.run)
            c, r = METHODS["HTSR"]
            s1map = df[(df.corpus == c) & (df.rerank == r) & (df.K == a.K) & (df.ctx_expansion == 0)] \
                .drop_duplicates("qid").set_index("qid")["s1_doc_candidates"]
            s1map = s1map.reindex(s.index)
            s1_all = [bool(gold.get(q)) and set(gold.get(q, [])) <= set(list(c) if c is not None else [])
                      for q, c in s1map.items()]
            s1_all = np.array(s1_all)
            e["stage1_miss"] = round(100 * float((~s1_all).mean()), 1)
            e["stage1_hit_doc_miss"] = round(100 * float((s1_all & (s.doc_hit_strict.values == 0)).mean()), 1)
            e["mean_stage1_filings"] = round(float(np.mean([len(list(c)) if c is not None else 0 for c in s1map])), 1)
        out["errors"][name] = e
    OUT.mkdir(exist_ok=True)
    (OUT / f"{a.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(f"== {a.name} ({a.run}) K={a.K} ctx={a.ctx} per_level={a.per_level}")
    print(pd.DataFrame(tab).T.to_string())
    for k, v in out["tests"].items():
        print(" ", k, json.dumps(v, default=float))
    print("  errors:", json.dumps(out["errors"]))
    print("  levels DR:", {k: {lv: x["DR"] for lv, x in v.items()} for k, v in out["levels"].items()})


if __name__ == "__main__":
    main()
