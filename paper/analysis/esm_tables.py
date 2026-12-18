"""Build the supplementary result tables (Tables S6-S9) from paper/analysis/out/final_*.json and the
additional-experiment parquet files in results/paper/; writes paper/esm_results.tex.

  python paper/analysis/esm_tables.py
"""
import json
from pathlib import Path
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import PAPER_RESULTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
EXT = PAPER_RESULTS
CFGS = [("sLLM/Local", "final_sLLM_Local", 799), ("LLM/Local", "final_LLM_Local", 2800),
        ("LLM/Local, 200 per level", "final_LLM_Local_200pl", 799), ("sLLM/Gemini", "final_sLLM_Gemini", 799),
        ("LLM/Gemini", "final_LLM_Gemini", 2800), ("LLM/Gemini, 200 per level", "final_LLM_Gemini_200pl", 799)]
ROWS = [("FDR/CFT", "FDR over CFT"), ("FDR/SDC", "FDR over SDC"), ("HTSR", "HTSR over SDC"), ("LAR", "LAR over SDC"), ("Oracle/SDC", "Oracle")]


def p_fmt(p):
    return "$p<.001$" if p < 0.001 else f"$p={p:.3f}$".replace("=0.", "=.")


def test_cell(t):
    s = []
    for m in ["SEH", "DR"]:
        x = t[m]; s.append(f"{m} {x['gain_pp']:+.1f}, {p_fmt(x['p'])}")
    lo, hi = t["EC"]["ci_pp"]; s.append(f"EC [{lo:+.1f}, {hi:+.1f}]")
    return "; ".join(s)


def table_s6():
    L = [r"""\section*{Supplementary Table S6. Results in Every Configuration}
\setcounter{table}{5}
\begin{table}[!htbp]
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\caption{SEH, EC, and DR (\%) of every method in every QA configuration ($K = 10$, context window 5,000), with the paired test against FDR over the CFT (difference in pp; McNemar $p$ for SEH and DR, bootstrap 95\% CI for EC). ``200 per level'' restricts the Claude set to its first 200 questions per level (199 for L3), matching the size and level mix of the sLLM benchmark.}
\begin{tabular}{llccc>{\raggedright\arraybackslash}p{6.2cm}}
\toprule
Configuration & Method & SEH & EC & DR & Difference from FDR over CFT\\
\midrule"""]
    for name, f, n in CFGS:
        p = OUT / f"{f}.json"
        if not p.exists():
            L.append(f"{name} & \\multicolumn{{5}}{{l}}{{(not available)}}\\\\\n\\midrule"); continue
        j = json.loads(p.read_text())
        first = True
        for key, label in ROWS:
            if key not in j["table"]:
                continue
            r = j["table"][key]
            tk = {"FDR/SDC": "FDR/SDC vs FDR/CFT", "HTSR": "HTSR vs FDR/CFT", "LAR": "LAR vs FDR/CFT", "Oracle/SDC": "Oracle/SDC vs FDR/CFT"}.get(key)
            tc = test_cell(j["tests"][tk]) if tk and tk in j["tests"] else "--"
            L.append(f"{name if first else ''} & {label} & {r['SEH']:.1f} & {r['EC']:.1f} & {r['DR']:.1f} & {tc}\\\\")
            first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"""\end{tabular}
\end{table}""")
    # error decomposition
    L.append(r"""
\section*{Supplementary Table S7. Outcome Decomposition}
\begin{table}[!htbp]
\centering\scriptsize
\caption{Outcome of each question in every configuration (\% of questions; $K = 10$, context window 5,000): gold filing missed / filing found but evidence incomplete / all evidence retrieved.}
\begin{tabular}{lccc}
\toprule
Configuration & FDR over CFT & HTSR over SDC & LAR over SDC\\
\midrule""")
    for name, f, n in CFGS:
        p = OUT / f"{f}.json"
        if not p.exists():
            continue
        e = json.loads(p.read_text())["errors"]
        cell = lambda k: (f"{e[k]['doc_miss']:.1f} / {e[k]['doc_hit_evidence_miss']:.1f} / {e[k]['full_hit']:.1f}" if k in e else "--")
        L.append(f"{name} & {cell('FDR/CFT')} & {cell('HTSR')} & {cell('LAR')}\\\\")
    L.append(r"""\bottomrule
\end{tabular}
\end{table}""")
    return "\n".join(L)


def table_s7_s8():
    L = []
    sw = EXT / "sllm_local" / "sweep.pl100.parquet"
    if sw.exists():
        d = pd.read_parquet(sw); x = d[(d.K == 10) & (d.ctx == 5000)]
        g = x.groupby(["summ", "docs"]).agg(SEH=("SEH", "mean"), EC=("EC", "mean"), DR=("DR", "mean"),
                                           s1=("s1_gold_all", "mean"), nd=("n_s1_docs", "mean"), sec=("sec", "mean")).reset_index()
        L.append(r"""\section*{Supplementary Table S8. HTSR Parameter Sensitivity}
\setcounter{table}{7}
\begin{table}[!htbp]
\centering\scriptsize
\caption{HTSR with different Stage~1 settings on 400 sLLM/Local questions (first 100 per level; $K = 10$, context window 5,000). Summary entries kept: the Stage~1 cross-encoder rescores three times this number of dense candidates. Filings: the cap on candidate filings after company--year deduplication. Stage~1 recall: share of questions whose gold filing(s) are all among the candidate filings. Time: mean wall-clock seconds per question on one RTX 3090 Ti. The default setting is 300 entries (\texttt{top\_summ\_chunks}=100) and 60 filings.}
\begin{tabular}{rrccccrr}
\toprule
Entries kept & Filing cap & SEH (\%) & EC (\%) & DR (\%) & Stage~1 recall (\%) & Filings & Time (s)\\
\midrule""")
        for _, r in g.sort_values(["summ", "docs"]).iterrows():
            L.append(f"{int(r.summ)*3} & {int(r.docs)} & {100*r.SEH:.1f} & {100*r.EC:.1f} & {100*r.DR:.1f} & {100*r.s1:.1f} & {r.nd:.1f} & {r.sec:.2f}\\\\")
        L.append(r"""\bottomrule
\end{tabular}
\end{table}""")
    rows = []
    f = EXT / "sllm_local" / "fdr.parquet"
    if f.exists():
        x = pd.read_parquet(f); x = x[(x.K == 10) & (x.ctx == 5000)]
        rows.append(("FDR (dense top-50 + rerank)", "sLLM/Local", x.sec.mean(), x.sec.median(), x.sec.quantile(.95)))
    if sw.exists():
        x = pd.read_parquet(sw); x = x[(x.K == 10) & (x.ctx == 5000) & (x.summ == 100) & (x.docs == 60)]
        rows.append(("HTSR (default setting)", "sLLM/Local", x.sec.mean(), x.sec.median(), x.sec.quantile(.95)))
    f = EXT / "sllm_gemini" / "lar.parquet"
    if f.exists():
        x = pd.read_parquet(f); x = x[(x.K == 10) & (x.ctx == 5000)]
        rows.append(("LAR (incl. hosted LLM call)", "sLLM/Gemini", x.sec.mean(), x.sec.median(), x.sec.quantile(.95)))
    if rows:
        L.append(r"""\section*{Supplementary Table S9. Query Latency}
\setcounter{table}{8}
\begin{table}[!htbp]
\centering\scriptsize
\caption{Wall-clock seconds per question (one RTX 3090 Ti; query embeddings precomputed; LAR includes one call to gemini-3.1-flash-lite-preview). Index construction is a one-off cost: embedding the three chunk corpora and the summary index (about 750,000 entries) with jina-embeddings-v2-base-en took about 80 minutes.}
\begin{tabular}{llrrr}
\toprule
Method & Configuration & Mean & Median & 95th percentile\\
\midrule""")
        for a, b, m, md, p95 in rows:
            L.append(f"{a} & {b} & {m:.2f} & {md:.2f} & {p95:.2f}\\\\")
        L.append(r"""\bottomrule
\end{tabular}
\end{table}""")
    return "\n".join(L)


if __name__ == "__main__":
    (ROOT / "esm_results.tex").write_text("\\clearpage\n" + table_s6() + "\n\n" + table_s7_s8() + "\n")
    print("esm_results.tex")
