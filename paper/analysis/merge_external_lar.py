"""Add an LAR result computed by paper/experiments/extra_eval.py (e.g. sLLM/Gemini) to the JSON output
of analyze_run.py as the LAR entry.

  python paper/analysis/merge_external_lar.py <run_id> <json name> <lar.parquet>
Questions are paired with FDR/CFT by qid for McNemar and bootstrap tests (K=10, ctx=5000).
"""
import sys, json
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_run import RES, OUT, mcnemar, boot

run, name, lar_path = sys.argv[1:4]
out = json.loads((OUT / f"{name}.json").read_text())
d = pd.read_parquet(RES / run / "records.parquet", columns=["corpus", "rerank", "K", "ctx_expansion", "qid", "level",
                                                               "doc_hit_strict", "must_include_strict_hit", "must_include_hit_ratio"])
base = d[(d.corpus == "cleaned_full") & (d.rerank == "rerank") & (d.K == 10) & (d.ctx_expansion == 5000)].drop_duplicates("qid").set_index("qid").sort_index()
lar = pd.read_parquet(lar_path)
lar = lar[(lar.K == 10) & (lar.ctx == 5000)].drop_duplicates("qid").set_index("qid").reindex(base.index)
assert lar["DR"].notna().all(), "some questions are missing from the LAR results"
col = {"SEH": ("must_include_strict_hit", "SEH"), "EC": ("must_include_hit_ratio", "EC"), "DR": ("doc_hit_strict", "DR")}
out["table"]["LAR"] = dict({m: round(100 * float(lar[c2].mean()), 2) for m, (_, c2) in col.items()}, n=int(len(lar)))
t = {}
for m in ["SEH", "DR"]:
    p, b01, b10 = mcnemar(base[col[m][0]].values, lar[col[m][1]].values)
    t[m] = {"p": p, "gain_pp": round(100 * (lar[col[m][1]].mean() - base[col[m][0]].mean()), 2), "wins": b01, "losses": b10}
lo, hi = boot(base[col["EC"][0]].values, lar["EC"].values)
t["EC"] = {"ci_pp": [round(100 * lo, 2), round(100 * hi, 2)], "gain_pp": round(100 * (lar["EC"].mean() - base[col["EC"][0]].mean()), 2)}
out["tests"]["LAR vs FDR/CFT"] = t
out["levels"]["LAR"] = {int(lv): {"SEH": round(100 * float(g.SEH.mean()), 1), "EC": round(100 * float(g.EC.mean()), 1),
                                  "DR": round(100 * float(g.DR.mean()), 1)} for lv, g in lar.groupby("level")}
out["errors"]["LAR"] = {"doc_miss": round(100 * float((lar.DR == 0).mean()), 1),
                        "doc_hit_evidence_miss": round(100 * float(((lar.DR == 1) & (lar.SEH == 0)).mean()), 1),
                        "full_hit": round(100 * float((lar.SEH == 1).mean()), 1)}
out["lar_source"] = str(lar_path)
(OUT / f"{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
print(json.dumps({"LAR": out["table"]["LAR"], "tests": t, "levels": out["levels"]["LAR"]}, default=float))
