"""Every number in the main-text tables, the supplementary result tables, and Fig. 3 comes from this script.

Inputs: results/paper/<setting>/v5_scores*.parquet (per-question scores from rescore.py, source-aware evidence matcher) and the
additional experiment files (matched routing, HTSR 2x2, independent set, chunk sizes, latency, end-to-end, parsing validation).
Rules: percentages are computed from integer counts and rounded once, at output; differences from unrounded means.
Integrity checks (assert): 798 questions (799 minus the excluded record) per method in the main configuration, gold filings for every question,
EC >= SEH per question, the four outcome cells partition the questions, level counts sum to the total.
  python paper/analysis/make_tables.py
Writes tab_main.tex, tab_errors.tex, tab_components.tex, tab_level.tex, esm_v5.tex, esm_v5_s2.tex, analysis/out/v5_numbers.json
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import PAPER_RESULTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
EXT = PAPER_RESULTS
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments"))
from analyze_run import mcnemar, boot  # noqa: E402
from evidence import EXCLUDED_QIDS  # noqa: E402
N_BENCH = 799 - len(EXCLUDED_QIDS)   # 798

SETTING = {"sLLM/Local": "sllm_local", "LLM/Local": "llm_local", "sLLM/Gemini": "sllm_gemini", "LLM/Gemini": "llm_gemini"}
K = 10
FINAL = "HTSR cap20 s1off"          # validated HTSR configuration (set by choose_htsr below)
LABEL = {"FDR/CFT": "FDR over CFT (baseline)", "FDR/SDC": "FDR over SDC", "BM25/CFT": "BM25 over CFT", "Hybrid/CFT": "Hybrid over CFT",
         "BM25/SDC": "BM25 over SDC", "Hybrid/SDC": "Hybrid over SDC", "HTSR": "HTSR over SDC, default", "LAR": "LAR over SDC",
         "RMR": "RMR over SDC", "RMR/CFT": "RMR over CFT", "Oracle/SDC": "Oracle over SDC", "Oracle/CFT": "Oracle over CFT",
         "RMR-M/SDC": "RMR-M over SDC", "RMR-M/CFT": "RMR-M over CFT", "LAR-M/SDC": "LAR-M over SDC", "LAR-M/CFT": "LAR-M over CFT",
         "HTSR s2 only": "HTSR over SDC, 60 filings, Stage~2 reranking only"}


def pct(x):
    return f"{100 * x:.1f}"


def pf(p):
    return "$<.001$" if p < 0.001 else f"${p:.3f}$".replace("0.", ".")


def lab(m):
    if m.startswith("HTSR cap"):
        cap = m.split("cap")[1].split()[0]
        s1 = "Stage~2 reranking only" if "s1off" in m else "both stages reranked"
        return f"HTSR over SDC, {cap} filings, {s1}"
    return LABEL.get(m, m)


def rp(f, exclude=True, **kw):
    """read a per-question result file; the excluded benchmark record (EXCLUDED_QIDS) is dropped."""
    x = pd.read_parquet(f, **kw)
    return x[~x.qid.isin(EXCLUDED_QIDS)] if exclude and "qid" in x.columns else x


def scores(st, split="bench", k=K, exclude=True):
    fs = sorted((EXT / st).glob("v5_scores*.parquet"))
    d = pd.concat([rp(f, exclude) for f in fs], ignore_index=True)
    d = d[(d.split == split) & (d.K == k)]
    if (d.method == "LAR").groupby(d.file == "v4_lar").any().get(True, False):
        d = d[~((d.method == "LAR") & (d.file != "v4_lar"))]
    return d.drop_duplicates(["method", "qid"], keep="first")


def qa_meta(st):
    """qid -> (company of DOC1, level) for the cluster bootstrap."""
    from rescore import load_qas
    from eval_stage2 import core
    out = {}
    for qid, (q, sp) in load_qas(st).items():
        out[qid] = core(q.get("doc_company") or "")
    return out


def holm(ps):
    ps = np.asarray(ps, float); n = len(ps); o = np.argsort(ps); adj = np.empty(n); run = 0
    for i, j in enumerate(o):
        run = max(run, (n - i) * ps[j]); adj[j] = min(1.0, run)
    return adj


def cluster_boot(a, b, cl, reps=2000, seed=0):
    """paired cluster bootstrap (clusters = companies): 95% CI of mean(b - a)."""
    d = pd.DataFrame({"d": np.asarray(b, float) - np.asarray(a, float), "c": cl})
    g = d.groupby("c").d.agg(["sum", "count"])
    s, n = g["sum"].values, g["count"].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (reps, len(g)))
    m = s[idx].sum(1) / n[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compare(d, base, others, clusters=None):
    b = d[d.method == base].set_index("qid").sort_index()
    out = {}
    for m in others:
        x = d[d.method == m].set_index("qid").reindex(b.index)
        if x.DR.isna().any():
            continue
        t = {}
        for k in ["SEH", "DR"]:
            p, w, l = mcnemar(b[k].values, x[k].values)
            t[k] = {"gain": 100 * (x[k].mean() - b[k].mean()), "p": p, "w": w, "l": l}
            if clusters is not None:
                lo, hi = cluster_boot(b[k].values, x[k].values, [clusters.get(q, q) for q in b.index])
                t[k]["clo"], t[k]["chi"] = 100 * lo, 100 * hi
        lo, hi = boot(b.EC.values, x.EC.values)
        t["EC"] = {"gain": 100 * (x.EC.mean() - b.EC.mean()), "lo": 100 * lo, "hi": 100 * hi}
        out[m] = t
    return out


def summary(d):
    return d.groupby("method")[["SEH", "EC", "DR", "SEH_v4", "SEH_lex", "EC_lex", "SEH_del"]].mean() * 100


def check(d, n_expected):
    for m, g in d.groupby("method"):
        assert g.qid.nunique() == len(g) == n_expected, (m, len(g))
    assert (d.EC >= d.SEH - 1e-9).all(), "EC < SEH"
    assert (d.n_obj > 0).all(), "question without evidence objects"


def val_ids():
    """held-out questions minus the 4 whose wording repeats a benchmark question (427)."""
    import re
    from rescore import load_qas
    qa = load_qas("sllm_local")
    n = lambda q: re.sub(r"\W+", " ", q["query"].lower()).strip()
    bench = {n(q) for q, sp in qa.values() if sp == "bench"}
    return {qid for qid, (q, sp) in qa.items() if sp == "val" and n(q) not in bench}


def choose_htsr():
    """validation (427 held-out questions): highest SEH among the four 2x2 configurations."""
    v = scores("sllm_local", "val")
    v = v[v.qid.isin(val_ids())]
    c = {"HTSR cap60": "HTSR cap60 s1on", "HTSR cap20": "HTSR cap20 s1on", "HTSR cap60 s1off": "HTSR cap60 s1off",
         "HTSR cap20 s1off": "HTSR cap20 s1off"}
    v = v[v.method.isin(c)].copy(); v["cfg"] = v.method.map(c)
    g = v.groupby("cfg").agg(SEH=("SEH", "mean"), DR=("DR", "mean"), EC=("EC", "mean"), n=("qid", "nunique"))
    best = g.SEH.idxmax()
    return best, g


def main():
    global FINAL
    OUT.mkdir(exist_ok=True)
    nums = {}
    best, val = choose_htsr()
    nums["htsr_val"] = val.to_dict(orient="index"); nums["htsr_choice"] = best
    FINAL = {"HTSR cap20 s1on": "HTSR cap20", "HTSR cap60 s1on": "HTSR", "HTSR cap60 s1off": "HTSR s2 only"}.get(best, best)
    print("validated HTSR:", best, "->", FINAL)

    allres = {}
    for cfg, st in SETTING.items():
        try:
            allres[cfg] = scores(st)
        except Exception as e:  # noqa: BLE001
            print(cfg, "not ready:", e)
    d = allres["sLLM/Local"]
    cl = qa_meta("sllm_local")
    main_rows = ["FDR/SDC", "BM25/CFT", "Hybrid/CFT", "HTSR", FINAL, "LAR", "RMR/CFT", "RMR"]
    main_rows = [m for m in main_rows if m in set(d.method)]
    check(d[d.method.isin(["FDR/CFT"] + main_rows + ["Oracle/SDC", "Oracle/CFT"])], 798)
    tests = compare(d, "FDR/CFT", main_rows + ["Oracle/SDC"], clusters=cl)
    for k in ["SEH", "DR"]:
        for m, pa in zip(main_rows, holm([tests[m][k]["p"] for m in main_rows])):
            tests[m][k]["p_holm"] = pa
    S = summary(d)
    nums["main"] = S.to_dict(orient="index"); nums["tests"] = tests; nums["final"] = FINAL

    # ---------------- Table: main
    L = [r"""\begin{table}[!htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{Retrieval methods at the main operating point (sLLM/Local, $K = 10$, context window 5,000 characters, $n = 798$; SEH, EC, and DR in \%). Differences are against FDR over the CFT, in pp, with the Holm-adjusted McNemar $p$ and the questions won/lost (SEH, DR) or the paired bootstrap 95\% CI without multiplicity adjustment (EC).}
\label{tab:main}
\begin{tabular}{>{\raggedright\arraybackslash}p{3.0cm}rrr>{\raggedright\arraybackslash}p{2.75cm}>{\raggedright\arraybackslash}p{2.75cm}>{\raggedright\arraybackslash}p{2.1cm}}
\toprule
Method & SEH & EC & DR & $\Delta$SEH & $\Delta$DR & $\Delta$EC [CI]\\
\midrule"""]
    for m in ["FDR/CFT"] + main_rows:
        r = S.loc[m]
        if m == "FDR/CFT":
            cells = ["--", "--", "--"]
        else:
            t = tests[m]
            cells = [f"{t['SEH']['gain']:+.1f} ({pf(t['SEH']['p_holm'])}; {t['SEH']['w']}/{t['SEH']['l']})",
                     f"{t['DR']['gain']:+.1f} ({pf(t['DR']['p_holm'])}; {t['DR']['w']}/{t['DR']['l']})",
                     f"{t['EC']['gain']:+.1f} [{t['EC']['lo']:+.1f}, {t['EC']['hi']:+.1f}]"]
        name = ("HTSR over SDC, validated$^{a}$" if m == FINAL else lab(m))
        L.append(f"{name} & {r.SEH:.1f} & {r.EC:.1f} & {r.DR:.1f} & " + " & ".join(cells) + r"\\")
        if m in ("Hybrid/CFT", FINAL):
            L.append(r"\addlinespace")
    L.append(r"\midrule")
    for m in ["Oracle/SDC", "Oracle/CFT"]:
        r = S.loc[m]
        L.append(f"{lab(m)} & {r.SEH:.1f} & {r.EC:.1f} & {r.DR:.1f} & \\multicolumn{{3}}{{l}}{{diagnostic reference (gold filings given)}}\\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\tabnote{$^{a}$20 candidate filings, Stage~2 reranking only; chosen on the 427 held-out questions before it was run on the benchmark (\secref{sec:cost}); the default uses 60 filings and reranks both stages. Hybrid: dense and BM25 top-50 fused by reciprocal rank. RMR over CFT applies the same filing filter to the flat corpus. Percentages are computed from question counts and rounded once; differences are computed from unrounded values.}",
          r"\end{table}"]
    (ROOT / "tab_main.tex").write_text("\n".join(L) + "\n")

    # ---------------- Table: outcomes
    meths = ["FDR/CFT", "BM25/CFT", "Hybrid/CFT", FINAL, "LAR", "RMR", "Oracle/SDC"]
    L = [r"""\begin{table}[!htbp]
\centering
\footnotesize
\caption{Outcome of each question at the main operating point (sLLM/Local, $K = 10$, context window 5,000; \% of 798 questions). DR = 1: all gold filings among the top-10 results; SEH = 1: every evidence anchor retrieved from its source filing.}
\label{tab:errors}
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{Gold filing(s) missed (DR = 0)} & \multicolumn{2}{c}{Gold filing(s) found (DR = 1)}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Method & SEH = 0 & SEH = 1 & SEH = 0 & SEH = 1\\
\midrule"""]
    out4 = {}
    for m in meths:
        x = d[d.method == m]
        cnt = [int(((x.DR == a) & (x.SEH == b)).sum()) for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]]
        assert sum(cnt) == len(x) == 798
        out4[m] = {"counts": cnt, "pct": [100 * c / len(x) for c in cnt]}
        L.append(f"{('HTSR over SDC, validated' if m == FINAL else lab(m)).replace(' (baseline)', '')} & " + " & ".join(pct(c / len(x)) for c in cnt) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\tabnote{Each row partitions the 798 questions; rounded shares may sum to 100 $\pm$ 0.1. SEH = 1 with DR = 0 cannot occur in this benchmark: every question has at least one evidence object from each of its gold filings (checked for all 199 L4 questions), so SEH = 1 implies that every gold filing is among the top-10 results.}",
          r"\end{table}"]
    (ROOT / "tab_errors.tex").write_text("\n".join(L) + "\n")
    nums["outcomes"] = out4

    # ---------------- Table: components
    comp = [("FDR/CFT (no rerank)", "FDR over CFT", "none"), ("FDR/CFT", "FDR over CFT", "chunks"),
            ("BM25/CFT (no rerank)", "BM25 over CFT", "none"), ("BM25/CFT", "BM25 over CFT", "chunks"), ("Hybrid/CFT", "Hybrid over CFT", "chunks"),
            ("FDR/SDC (no rerank)", "FDR over SDC", "none"), ("FDR/SDC", "FDR over SDC", "chunks"),
            ("BM25/SDC", "BM25 over SDC", "chunks"), ("Hybrid/SDC", "Hybrid over SDC", "chunks"),
            ("HTSR no rerank", "HTSR, 60 filings", "none"), ("HTSR s1 only", "HTSR, 60 filings", "Stage~1 only"),
            ("HTSR s2 only", "HTSR, 60 filings", "Stage~2 only"), ("HTSR", "HTSR, 60 filings", "both stages (default)"),
            ("HTSR cap20 s1off", "HTSR, 20 filings", "Stage~2 only"), ("HTSR cap20", "HTSR, 20 filings", "both stages"),
            ("LAR (no rerank)", "LAR over SDC", "none"), ("LAR", "LAR over SDC", "chunks"),
            ("RMR/CFT", "RMR over CFT", "chunks"), ("RMR", "RMR over SDC", "chunks")]
    L = [r"\section*{Supplementary Table S17. Component Comparison}", r"\setcounter{table}{16}", r"""\begin{table}[!htbp]
\centering
\footnotesize
\caption{Component comparison: each method with and without reranking (sLLM/Local, $K = 10$, context window 5,000; \%).}
\begin{tabular}{llccc}
\toprule
Method & Reranking & SEH (\%) & EC (\%) & DR (\%)\\
\midrule"""]
    prev = None
    for key, name, rr in comp:
        if key not in S.index:
            continue
        grp = name.split(" over ")[0].split(",")[0]
        if prev and grp != prev and grp in ("FDR", "HTSR", "LAR", "RMR"):
            L.append(r"\addlinespace")
        prev = grp
        r = S.loc[key]
        L.append(f"{name} & {rr} & {r.SEH:.1f} & {r.EC:.1f} & {r.DR:.1f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    nums["components_tex"] = L

    # ---------------- Table: levels
    lv_m = ["FDR/CFT", FINAL, "LAR", "RMR", "Oracle/SDC"]
    short = {"FDR/CFT": "FDR", "Hybrid/CFT": "Hybrid", FINAL: "HTSR$^{a}$", "LAR": "LAR", "RMR": "RMR", "Oracle/SDC": "Oracle"}
    L = [r"""\begin{table}[!htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{DR / SEH (\%) by difficulty level and, for L4, by comparison type (sLLM/Local, $K = 10$, context window 5,000).}
\label{tab:level}
\begin{tabular}{lr""" + "c" * len(lv_m) + r"""}
\toprule
Questions & $n$ & """ + " & ".join(short[m] for m in lv_m) + r"""\\
\midrule"""]
    rows = [("L1 (single span)", d.level == 1), ("L2 (table/numeric)", d.level == 2), ("L3 (two spans, one filing)", d.level == 3),
            ("L4 (two filings)", d.level == 4), (r"\quad two companies, same year", (d.level == 4) & (d.l4_mode == "cross_company")),
            (r"\quad one company, two years", (d.level == 4) & (d.l4_mode == "same_company_diff_year"))]
    lv_nums, ntot = {}, 0
    for name, mask in rows:
        x = d[mask]
        n = x[x.method == "FDR/CFT"].qid.nunique()
        if name.startswith("L"):
            ntot += n
        cells = []
        for m in lv_m:
            y = x[x.method == m]
            cells.append(f"{pct(y.DR.mean())} / {pct(y.SEH.mean())}")
            lv_nums.setdefault(name, {})[m] = (100 * y.DR.mean(), 100 * y.SEH.mean(), int(y.DR.sum()), int(y.SEH.sum()), len(y))
        L.append(f"{name} & {n} & " + " & ".join(cells) + r"\\")
    assert ntot == 798
    L += [r"\bottomrule", r"\end{tabular}", r"\tabnote{$^{a}$HTSR in its validated configuration (" + lab(FINAL).split(", ", 1)[1] + ").}", r"\end{table}"]
    (ROOT / "tab_level.tex").write_text("\n".join(L) + "\n")
    nums["levels"] = lv_nums

    # ---------------- ESM
    E = esm(d, allres, S, FINAL, nums)
    (ROOT / "esm_v5.tex").write_text("\n".join(E["main"] + nums.pop("components_tex")) + "\n")
    (ROOT / "esm_v5_s2.tex").write_text("\n".join(E["S2"]) + "\n")
    (OUT / "v5_numbers.json").write_text(json.dumps(nums, indent=1, default=float))
    print((S[["SEH", "EC", "DR", "SEH_v4", "SEH_lex"]]).round(2).to_string())
    print("written: tab_main.tex tab_errors.tex tab_components.tex tab_level.tex esm_v5.tex esm_v5_s2.tex analysis/out/v5_numbers.json")


def table(caption, cols, header, rows, label=None, size=r"\scriptsize", note=None):
    L = [r"\begin{table}[!htbp]", r"\centering" + size, r"\caption{" + caption + "}"]
    if label:
        L.append(r"\label{" + label + "}")
    L += [r"\begin{tabular}{" + cols + "}", r"\toprule", header + r"\\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"]
    if note:
        L.append(r"\par\smallskip\parbox{\linewidth}{\footnotesize " + note + "}")
    L.append(r"\end{table}")
    return L


def esm(d, allres, S, FINAL, nums):
    E, P = [], {}
    # S2: by K
    fs = sorted((EXT / "sllm_local").glob("v5_scores*.parquet"))
    allk = pd.concat([rp(f) for f in fs], ignore_index=True)
    allk = allk[allk.split == "bench"].drop_duplicates(["method", "qid", "K"])
    ks = sorted(allk.K.unique())
    rows = []
    for m in ["FDR/CFT", "Hybrid/CFT", FINAL, "LAR", "RMR", "Oracle/SDC"]:
        x = allk[allk.method == m]
        g = x.groupby("K")[["DR", "SEH"]].mean()
        rows.append(f"{lab(m).replace(' (baseline)', '')} & DR & " + " & ".join(pct(g.loc[k, 'DR']) for k in ks) + r"\\")
        rows.append(" & SEH & " + " & ".join(pct(g.loc[k, 'SEH']) for k in ks) + r"\\")
    P["S2"] = [r"\section*{Supplementary Table S2. Results by Retrieval Budget}", r"\setcounter{table}{1}"] + table(
        "DR and SEH (\\%) as a function of the retrieval budget $K$ (sLLM/Local, context window 5,000, $n = 798$).",
        "ll" + "c" * len(ks), "Method & Metric & " + " & ".join(f"$K={k}$" for k in ks), rows)
    # the same retrieved chunks scored without the context window (window 0) and with it (5,000), K = 10
    w0 = []
    for m in ["FDR/CFT", "FDR/SDC", "BM25/CFT", "Hybrid/CFT", "HTSR", FINAL, "LAR", "RMR/CFT", "RMR", "Oracle/SDC", "Oracle/CFT"]:
        y = d[d.method == m]
        if len(y):
            w0.append(f"{lab(m).replace(' (baseline)', '')} & {pct(y.SEH_del.mean())} & {pct(y.SEH.mean())} & {pct(y.EC_del.mean())} & {pct(y.EC.mean())}\\\\")
    P["S2"] += [r"\addtocounter{table}{-1}"] + table(
        "(continued) SEH and EC (\\%) of the same top-10 chunks scored on the retrieved chunks alone (window 0) and with the 5,000-character context window on each side used in the main text (sLLM/Local, $n = 798$). DR does not depend on the window. Windows stay inside the chunk's filing: in the SDC they extend first within the chunk's Item and then into the adjacent Items in 10-K Item order; in the CFT, which has no Items, they extend along the flat text of the filing.",
        "lcccc", "Method & SEH (0) & SEH (5,000) & EC (0) & EC (5,000)", w0)

    # S6 every configuration (+ cluster bootstrap for the main configuration in S16)
    E += [r"\clearpage", r"\section*{Supplementary Table S6. Results in Every Configuration}", r"\setcounter{table}{5}"]
    cfg_order = ["sLLM/Local", "LLM/Local", "LLM/Local, 200 per level", "sLLM/Gemini", "LLM/Gemini", "LLM/Gemini, 200 per level"]
    grid, rows = {}, []
    for cfg in cfg_order:
        base = cfg.split(",")[0]
        if base not in allres:
            continue
        x = allres[base]
        if "200 per level" in cfg:
            keep = []
            for lv, g in x[x.method == "FDR/CFT"].sort_values("qid").groupby("level"):
                keep += list(g.qid)[:200 - (1 if lv == 3 else 0)]
            x = x[x.qid.isin(set(keep))]
        ms = [m for m in ["FDR/CFT", "FDR/SDC", "BM25/CFT", "Hybrid/CFT", "HTSR", "LAR", "RMR", "Oracle/SDC"] if m in set(x.method)]
        t = compare(x, "FDR/CFT", [m for m in ms if m != "FDR/CFT"])
        Sx = summary(x)
        grid[cfg] = {"summary": Sx.to_dict(orient="index"), "tests": t, "n": int(x[x.method == "FDR/CFT"].qid.nunique())}
        first = True
        for m in ms:
            r = Sx.loc[m]
            cell = "--"
            if m in t:
                tt = t[m]
                cell = (f"SEH {tt['SEH']['gain']:+.1f}, {pf(tt['SEH']['p'])}; DR {tt['DR']['gain']:+.1f}, {pf(tt['DR']['p'])}; "
                        f"EC [{tt['EC']['lo']:+.1f}, {tt['EC']['hi']:+.1f}]")
            rows.append(f"{(cfg + ' ($n$ = ' + str(grid[cfg]['n']) + ')') if first else ''} & {lab(m).replace(' (baseline)', '').replace(', default', '')} & {r.SEH:.1f} & {r.EC:.1f} & {r.DR:.1f} & {cell}\\\\")
            first = False
        rows.append(r"\midrule")
    rows = rows[:-1]
    E += table("SEH, EC, and DR (\\%) of every method in every QA configuration ($K = 10$, context window 5,000; source-aware evidence matching), with the paired test against FDR over the CFT (difference in pp; McNemar $p$, unadjusted, for SEH and DR; bootstrap 95\\% CI for EC). HTSR is the default configuration. ``200 per level'' restricts the Claude set (700 per level) to its first 200 questions per level (199 for L3), approximately matching the level mix of the 798-question sLLM benchmark (200/200/199/199).",
               r"llccc>{\raggedright\arraybackslash}p{5.5cm}", "Configuration & Method & SEH & EC & DR & Difference from FDR over CFT", rows, size=r"\tiny")
    nums["grid"] = grid
    # S7 outcomes everywhere
    rows = []
    for cfg in ["sLLM/Local", "LLM/Local", "sLLM/Gemini", "LLM/Gemini"]:
        if cfg not in allres:
            continue
        x = allres[cfg]

        def c4(m):
            y = x[x.method == m]
            if y.empty:
                return "--"
            return " / ".join(pct(((y.DR == a) & (y.SEH == b)).mean()) for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)])
        rows.append(f"{cfg} & {c4('FDR/CFT')} & {c4('HTSR')} & {c4('LAR')} & {c4('RMR')}\\\\")
    E += [r"\section*{Supplementary Table S7. Outcome Decomposition in Every Configuration}"] + table(
        "Share of questions (\\%) with DR = 0 and SEH = 0 / DR = 0 and SEH = 1 / DR = 1 and SEH = 0 / DR = 1 and SEH = 1 ($K = 10$, context window 5,000).",
        "lllll", "Configuration & FDR over CFT & HTSR over SDC & LAR over SDC & RMR over SDC", rows, size=r"\tiny")

    # S8 HTSR: (a) 400-question sweep (lexical matching), (b) 2x2 on validation
    E += [r"\section*{Supplementary Table S8. HTSR Configuration}", r"\setcounter{table}{7}"]
    sw = EXT / "sllm_local" / "sweep.pl100.parquet"
    if sw.exists():
        x = rp(sw); x = x[(x.K == 10) & (x.ctx == 5000)]
        g = x.groupby(["summ", "docs"]).agg(SEH=("SEH", "mean"), EC=("EC", "mean"), DR=("DR", "mean"), s1=("s1_gold_all", "mean"),
                                           nd=("n_s1_docs", "mean"), sec=("sec", "mean")).reset_index()
        rows = [f"{int(r.summ)*3} & {int(r.docs)} & {pct(r.SEH)} & {pct(r.EC)} & {pct(r.DR)} & {pct(r.s1)} & {r.nd:.1f} & {r.sec:.2f}\\\\"
                for _, r in g.sort_values(["summ", "docs"]).iterrows()]
        E += table("(a) Exploratory sweep on 400 benchmark questions (first 100 per level; $K = 10$, context window 5,000; SEH and EC lexical, as computed before the configuration was fixed). Entries kept: the Stage~1 cross-encoder rescores three times this number of dense candidates. Filing cap: maximum number of candidate filings. Stage~1 recall: share of questions whose gold filing(s) are all among the candidates. Time: seconds per question while other jobs shared the GPU. Because this sweep reuses benchmark questions, it was not used to choose the configuration.",
                   "rrcccccr", "Entries kept & Filing cap & SEH & EC & DR & Stage~1 recall & Filings & Time (s)", rows)
    v = scores("sllm_local", "val")
    v = v[v.qid.isin(val_ids())]
    c = {"HTSR cap60": (60, "both stages"), "HTSR cap60 s1off": (60, "Stage~2 only"), "HTSR cap20": (20, "both stages"),
         "HTSR cap20 s1off": (20, "Stage~2 only")}
    rows = []
    vv = v[v.method.isin(c)]
    lvc = vv.drop_duplicates("qid").level.value_counts().sort_index().to_dict()
    for m, (cap, rr) in c.items():
        y = vv[vv.method == m]
        if y.empty:
            continue
        rows.append(f"{cap} & {rr} & {pct(y.SEH.mean())} & {pct(y.EC.mean())} & {pct(y.DR.mean())} & {len(y)}\\\\")
    E += [r"\addtocounter{table}{-1}"] + table("(b) The four configurations compared on the " + str(vv.qid.nunique()) + " held-out questions (" + ", ".join(f"L{k}: {n}" for k, n in lvc.items()) +
               "; no L3 question remained after the benchmark was drawn; 4 held-out questions whose wording repeats a benchmark question are excluded), $K = 10$, context window 5,000, source-aware evidence matching. The configuration with the highest SEH (in bold in the main text) was then run once on the benchmark. The held-out set was assembled after the benchmark results of the default configuration had been seen, so it is not a fully independent test.",
               "rlcccr", "Filing cap & Reranking & SEH & EC & DR & Questions", rows)
    # exact settings of the two HTSR configurations (code: src/method/method2.py, experiments/eval_stage2.py)
    fx = rp(EXT / "sllm_local" / "v5_htsr_cap20_s1off_bench.parquet").drop_duplicates("qid")
    E += [r"\addtocounter{table}{-1}"] + table(
        "(c) Settings of the default and the validated HTSR (as run; no further search). Stage~1 searches the summary index (Item and document summaries with key phrases); with Stage~1 reranking, dense search returns three times the retained number of entries and the cross-encoder keeps the top ones; without it, the dense top entries are kept. Filing scores are max-pooled over the retained entries, filings sharing a company and period-end year are deduplicated, and the cap is applied. Stage~2 searches the chunks of the candidate filings in the SDC.",
        "lcc", "Parameter & Default & Validated", [
            r"Stage~1 dense summary candidates & 900 & 300\\",
            r"Stage~1 cross-encoder reranking & yes (900 $\rightarrow$ 300) & no\\",
            r"Retained summary entries & 300 & 300\\",
            r"Filing score & max reranker score & max dense score\\",
            r"Filing cap (mean candidates, benchmark) & 60 (42) & 20 (" + f"{fx.n_s1_docs.mean():.1f}" + r")\\",
            r"Stage~2 dense candidates & 50 & 50\\",
            r"Stage~2 cross-encoder reranking & yes & yes\\",
            r"Final top-$K$ & 10 & 10\\",
            r"Fallback (no filing selected) & whole SDC & whole SDC\\"])
    # S9 latency
    lp = EXT / "sllm_local" / "v5_latency.parquet"
    if lp.exists():
        x = rp(lp); env = json.loads((EXT / "sllm_local" / "v5_latency_env.json").read_text())
        g = x.groupby("method")
        rows = []
        lat = {}
        for m in ["FDR/CFT", "BM25/CFT", "Hybrid/CFT", "HTSR", "RMR", "LAR", "LAR-M"]:
            if m not in g.groups:
                continue
            y = g.get_group(m)
            api = f"{y.api_sec.mean():.2f}" if "api_sec" in y and y.api_sec.notna().any() else "--"
            tok = f"{y.in_tok.mean():,.0f} / {y.out_tok.mean():.0f}" if "in_tok" in y and y.in_tok.notna().any() else "--"
            rows.append(f"{m} & {y.sec.mean():.2f} & {y.sec.median():.2f} & {y.sec.quantile(.95):.2f} & {y.ctx_tokens.mean():,.0f} & {api} & {tok}\\\\")
            lat[m] = {"mean": y.sec.mean(), "p50": y.sec.median(), "p95": y.sec.quantile(.95), "tokens": y.ctx_tokens.mean()}
        nums["latency"] = lat; nums["latency_env"] = env
        E += [r"\section*{Supplementary Table S9. Query Latency}", r"\setcounter{table}{8}"] + table(
            f"Online cost per question, measured in one process on one {env['gpu'].split(',')[0]} with no other GPU job, for the same {env['n_questions']} questions (25 per level), {env['reps']} repetitions in rotating method order after a warm-up, batch size 1, query embedding included. HTSR: validated configuration. LAR and LAR-M call gemini-3.1-flash-lite-preview over the network (API time and prompt/output tokens shown). Context tokens: tokens of the top-10 returned chunks (without context expansion), counted with the reranker's WordPiece tokenizer; this is the raw chunk text that a generator would receive, not the generator's own token count (about 5,500 gemini tokens per question in Table~S11). Offline costs, paid once: embedding the chunk corpora and the summary index (about 750,000 entries) took about 90 minutes on the same GPU; a BM25 index over the CFT took {env['bm25_index_build_sec']/60:.1f} minutes; the Item and document summaries were generated once with gemini-2.5-flash.",
            "lrrrrrr", "Method & Mean (s) & Median (s) & 95th pct. (s) & Context tokens & API (s) & LLM tokens in / out", rows)
    # S10 matching definitions
    rows = []
    for m in ["FDR/CFT", "FDR/SDC", "BM25/CFT", "Hybrid/CFT", "HTSR", FINAL, "LAR", "RMR", "Oracle/SDC"]:
        x = d[d.method == m]; y = x[x.level == 4]
        rows.append(f"{lab(m).replace(' (baseline)', '')} & {pct(x.SEH_lex.mean())} & {pct(x.SEH_v4.mean())} & {pct(x.SEH.mean())} & "
                    f"{pct(y.SEH_lex.mean())} & {pct(y.SEH_v4.mean())} & {pct(y.SEH.mean())}\\\\")
    E += [r"\section*{Supplementary Table S10. Evidence-Matching Definitions}", r"\setcounter{table}{9}"] + table(
        "SEH (\\%) under three matching definitions (sLLM/Local, $K = 10$, context window 5,000). Lexical: an anchor is credited if it occurs in text retrieved from any gold filing, after removing spaces and punctuation. Source-aware, loose: only from its source filing, same string matching. Strict (main text): source-aware, with numeric boundaries, sign, decimal and unit preserved, matching per retrieved candidate, and an anchor that occurs in both L4 contexts required from both filings (Note S3).",
        "lcccccc", r" & \multicolumn{3}{c}{All questions} & \multicolumn{3}{c}{L4 only}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}Method & lexical & loose & strict & lexical & loose & strict", rows)
    fa = EXT / "sllm_local" / "v6_free_audit.json"
    if fa.exists():
        A = json.loads(fa.read_text()); sc = A["scores"]
        nb = A["by_split"]["bench"]; ntot = sum(nb.values())
        nums["free_audit"] = {"n_objects": ntot, "n_free": ntot - nb.get("context", 0), "by_cause": nb, "scores": sc}
        rows = []
        for m in ["FDR/CFT", "FDR/SDC", "BM25/CFT", "Hybrid/CFT", "HTSR", FINAL, "LAR", "RMR/CFT", "RMR", "LAR-M/SDC", "RMR-M/SDC", "Oracle/SDC", "Oracle/CFT"]:
            if m not in sc:
                continue
            v = sc[m]
            name = "HTSR over SDC, validated" if m == FINAL else lab(m).replace(" (baseline)", "")
            rows.append(f"{name} & {v['fallback']['SEH']:.1f} & {v['fallback']['EC']:.1f} & {v['recovered']['SEH']:.1f} & {v['recovered']['EC']:.1f} & {v['confirmed']['SEH']:.1f} & {v['confirmed']['EC']:.1f}\\\\")
        E += [r"\addtocounter{table}{-1}"] + table(
            f"(continued) Source attribution of the evidence objects (sLLM/Local benchmark, $K = 10$; SEH and EC in \\%, $n = 798$ in every column). Of the {ntot:,} objects, {nb.get('context', 0):,} occur in the generation context of their filing; the other {ntot - nb.get('context', 0)} ({100*(ntot - nb.get('context', 0))/ntot:.1f}\\%), which the earlier scoring code let any gold filing satisfy, are all anchors of L3 questions that occur in the record's second context. An L3 record has one gold filing and takes both contexts from it, but the archive tags only the first context with the accession number, so these objects have a known source: the single gold filing. No object is ambiguous (in several gold filings) or absent from every context. Fallback: the earlier definition. Recovered: these objects assigned to the gold filing explicitly (current code). Source-confirmed: only objects whose source is tagged in the archived contexts (the second-context L3 anchors dropped; every question keeps at least one object). The Claude-generated sets show the same pattern (1,133 of 7,339 objects in LLM/Local, all second-context L3 anchors).",
            "lcccccc", r" & \multicolumn{2}{c}{Fallback} & \multicolumn{2}{c}{Recovered} & \multicolumn{2}{c}{Source-confirmed}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}Method & SEH & EC & SEH & EC & SEH & EC", rows)
    # S11 end to end
    f = EXT / "sllm_local" / "v5_e2e.parquet"
    if f.exists():
        x = rp(f)
        sd = scores("sllm_local")
        sd = sd[sd.method != "HTSR"].replace({"method": {FINAL: "HTSR"}})
        x = x.merge(sd[["method", "qid", "SEH", "SEH_del"]], on=["method", "qid"], how="left")
        g = x.groupby("method")
        rows, e2e = [], {}
        base = x[x.method == "FDR/CFT"].set_index("qid")
        for m in ["FDR/CFT", "Hybrid/CFT", "HTSR", "LAR", "RMR", "Oracle/SDC"]:
            if m not in g.groups:
                continue
            y = g.get_group(m).set_index("qid")
            bylv = y.groupby("level").correct_j1.mean() * 100
            p = mcnemar(base.correct_j1.reindex(y.index).values, y.correct_j1.values) if m != "FDR/CFT" else (float("nan"), 0, 0)
            rows.append(f"{lab(m).replace(' (baseline)', '').replace(', default', '')} & {100*y.correct_j1.mean():.0f} & {100*y.correct_j2.mean():.0f} & "
                        + " & ".join(f"{bylv.get(l, float('nan')):.0f}" for l in [1, 2, 3, 4]) +
                        f" & {100*y.insufficient.mean():.0f} & {100*y.SEH_del.mean():.0f} & {100*y.SEH.mean():.0f} & {y.input_tokens.mean():,.0f}\\\\")
            e2e[m] = {"acc_j1": y.correct_j1.mean(), "acc_j2": y.correct_j2.mean(), "ins": y.insufficient.mean(), "seh_del": y.SEH_del.mean(),
                      "seh": y.SEH.mean(), "tok": y.input_tokens.mean(), "p_vs_fdr": p[0], "w": p[1], "l": p[2]}
        agree = float((x.correct_j1 == x.correct_j2).mean())
        from sklearn.metrics import cohen_kappa_score
        kap = float(cohen_kappa_score(x.correct_j1, x.correct_j2))
        rel = {f"del{int(s)}": float(x[x.SEH_del == s].correct_j1.mean()) for s in [0, 1]}
        rel.update({f"exp{int(s)}": float(x[x.SEH == s].correct_j1.mean()) for s in [0, 1]})
        rel.update({f"n_del{int(s)}": int((x.SEH_del == s).sum()) for s in [0, 1]})
        nums["e2e"] = {"methods": e2e, "j1_j2_agreement": agree, "kappa": kap, "by_seh": rel, "n_q": int(x.qid.nunique())}
        E += [r"\section*{Supplementary Table S11. End-to-End Answer Accuracy Judged by LLMs}", r"\setcounter{table}{10}"] + table(
            f"Answers generated from each method's top-10 chunks (without context expansion) for {x.qid.nunique()} benchmark questions (the first 25 per level, sLLM/Local). Generator gemini-2.5-flash (temperature 0, same prompt and context budget for every method; Note S2). Accuracy (\\%): judge J1 = gemini-2.5-flash (the generator's model), J2 = gemini-3.1-pro-preview; the judges agree on {100*agree:.1f}\\% of answers (Cohen's $\\kappa$ = {kap:.2f}). Levels: J1. Insufficient: answer states that the context is insufficient. SEH: delivered = on the chunks given to the generator; expanded = with the 5,000-character windows. Human verification of a blinded 40-question subset (240 answers) has been prepared but not carried out, so all accuracies here are LLM-judged. The excluded benchmark record is not among the 100 questions, and both judges scored the same 600 answers (same question IDs).",
            "lrrrrrrrrrr", "Method & J1 & J2 & L1 & L2 & L3 & L4 & Insuff. & SEH deliv. & SEH exp. & Input tokens", rows, size=r"\tiny")
    # S12 parsing validation
    pv, cov, pv5 = EXT / "parse_validation.json", EXT / "xbrl_coverage.csv", EXT / "parse_validation_v5.json"
    if pv.exists() and cov.exists():
        J = json.loads(pv.read_text()); c = pd.read_csv(cov, dtype={"acc": str})
        u = [r for r in J["xbrl"]["per_filing"] if not r.get("missing") and r.get("stored", 0) > 0]
        nz = [r for r in J["xbrl"]["per_filing"] if not r.get("missing")]
        sm = lambda k: sum(r[k] for r in u)
        t = J["text"]; items = dict(t["item_ids_top"]); nf = t["n_filings_items"]
        c["usable"] = c.stored & (c.empty_share < 0.5)
        rows = [f"Filings with inline XBRL tags & {int(c.inline.sum())} of {len(c)} (the other {int((~c.inline).sum())}, almost all for fiscal 2016--2019, predate inline tagging)\\\\",
                f"\\quad with usable stored facts & {int(c.usable.sum())}\\\\",
                f"\\quad with stored facts lacking concept and value & {int((c.stored & ~c.usable).sum())} (mostly fiscal 2019--2020)\\\\",
                f"Sample (3 filings per fiscal year, seed 0) & {len(nz)} filings; {len(u)} with usable stored facts\\\\",
                f"\\quad numeric facts in the raw filings (distinct concept, period, dimensions, unit, value) & {sm('raw'):,}\\\\",
                f"\\quad recovered by the SDC (recall) & {sm('exact'):,} ({100*sm('exact')/sm('raw'):.1f}\\%)\\\\",
                f"\\quad stored facts confirmed by the raw filing (precision) & {sm('exact'):,} of {sm('stored'):,} ({100*sm('exact')/sm('stored'):.1f}\\%)\\\\",
                f"\\quad value / unit agreement when concept, period, dimensions match & {100*sm('value_ok')/sm('key_match'):.1f}\\% / {100*sm('unit_ok')/sm('key_match'):.1f}\\% of {sm('key_match'):,}\\\\",
                f"Benchmark anchors found in the SDC text of their filing (string presence) & {t['anchors_preserved']:,} of {t['anchors_checked']:,}\\\\",
                f"Filings with Items 1 / 1A / 7 / 8 in the SDC & " + " / ".join(f"{100*items.get(k,0)/nf:.1f}\\%" for k in ["item_1", "item_1a", "item_7", "financial_statements"]) + "\\\\"]
        if pv5.exists():
            V = json.loads(pv5.read_text())
            b = V.get("boundaries", {}).get("per_item", {})
            rows.append(r"Item boundaries in the sample (starts at its heading / ends where the next part begins) & " +
                        "; ".join(f"{k.replace('item_', 'Item ').upper().replace('ITEM', 'Item')} {v['start_ok']}/{v['n']}, {v['end_ok']}/{v['n']}" for k, v in b.items()) + r"\\")
            tb = V.get("tables", {})
            if tb:
                rows.append(f"Table geometry, {tb['n_tables']} sampled tables of Items 7 and 8 & cell recall {100*tb['cell_recall']:.1f}\\%, precision {100*tb['cell_precision']:.1f}\\%; rows identical {100*tb['row_agreement']:.1f}\\%; column mapping consistent {100*tb['col_consistency']:.1f}\\%; {tb['tables_all_rows_identical']} tables identical row by row\\\\")
            sv = V.get("summaries", {})
            if sv.get("n_judged"):
                T = sv["totals"]
                rows.append(f"Summary faithfulness, {sv['n_judged']} Item summaries (LLM-judged) & {T['supported']:,} of {T['n_statements']:,} statements supported ({100*sv['supported_share']:.1f}\\%), {T['unsupported']} unsupported, {T['contradicted']} contradicted; {sv['items_fully_supported']} summaries fully supported\\\\")
            nums["parse_v5"] = {"boundaries": b, "tables": {k: v for k, v in tb.items() if k != "per_table"},
                                "summaries": {k: v for k, v in sv.items() if k != "per_item"}}
        E += [r"\section*{Supplementary Table S12. Parsing Validation}", r"\setcounter{table}{11}"] + table(
            "Automatic validation of the SDC parsing against the raw filings. XBRL: inline facts re-extracted from the raw HTML with an independent parser (lxml; scale and sign applied) and matched to the stored facts on concept, period, dimensions, unit, and value; duplicates within a filing are counted once; the rates are conditional on filings with usable stored facts. Text: string presence of the benchmark anchors, not completeness of the evidence. Item boundaries: the SDC section located in the raw text (independent lxml rendering), Item 8 excluded because the SDC assembles it from the financial-statement pages. Tables: each sampled SDC table aligned with the raw table sharing most cell texts, rowspan/colspan expanded. Summaries: judged by gemini-3.1-pro-preview, a different model from the summarizer; not an expert judgment.",
            r">{\raggedright\arraybackslash}p{6.2cm}>{\raggedright\arraybackslash}p{7.6cm}", "Check & Result", rows)
    # S13 metadata routing under matched conditions + RMR/CFT
    mm = ["LAR", "RMR", "RMR/CFT", "LAR-M/SDC", "RMR-M/SDC", "LAR-M/CFT", "RMR-M/CFT"]
    mm = [m for m in mm if m in set(d.method)]
    if mm:
        x = d[d.method.isin(mm)]
        mt = pd.concat([rp(f) for f in (EXT / "sllm_local").glob("v5_matched.parquet")]) if (EXT / "sllm_local" / "v5_matched.parquet").exists() else None
        rows, mr = [], {}
        for m in mm:
            y = x[x.method == m]
            extra = "--"
            if mt is not None and m in set(mt.method):
                z = mt[(mt.method == m) & (mt.K == 10)]
                extra = f"{pct(z.pairs_exact.mean()) if 'pairs_exact' in z and z.pairs_exact.notna().any() else '--'} & {pct(z.gold_in_sel.mean())} & {z.n_docs.mean():.1f}"
            else:
                extra = "-- & -- & --"
            L4 = y[y.level == 4]
            rows.append(f"{lab(m)} & {pct(y.SEH.mean())} & {pct(y.EC.mean())} & {pct(y.DR.mean())} & {pct(L4.DR.mean())} & {extra}\\\\")
            mr[m] = {"SEH": y.SEH.mean(), "DR": y.DR.mean(), "EC": y.EC.mean(), "L4_DR": L4.DR.mean()}
        pairs = {}
        for a_, b_ in [("RMR/CFT", "RMR"), ("RMR-M/CFT", "RMR-M/SDC"), ("LAR-M/CFT", "LAR-M/SDC"), ("LAR-M/SDC", "RMR-M/SDC"), ("LAR", "LAR-M/SDC"), ("RMR", "RMR-M/SDC")]:
            if a_ in set(d.method) and b_ in set(d.method):
                t = compare(d, a_, [b_])[b_]
                pairs[f"{a_} -> {b_}"] = t
        nums["routing"] = {"methods": mr, "pairs": pairs}
        prow = []
        for k_, t in pairs.items():
            a_, b_ = k_.split(" -> ")
            prow.append(f"{lab(a_)} $\\rightarrow$ {lab(b_)} & {t['SEH']['gain']:+.1f} ({pf(t['SEH']['p'])}; {t['SEH']['w']}/{t['SEH']['l']}) & {t['DR']['gain']:+.1f} ({pf(t['DR']['p'])}; {t['DR']['w']}/{t['DR']['l']}) & [{t['EC']['lo']:+.1f}, {t['EC']['hi']:+.1f}]\\\\")
        E += [r"\section*{Supplementary Table S13. Metadata Routing under Matched Conditions}", r"\setcounter{table}{12}"] + table(
            "Metadata routers on the benchmark (sLLM/Local, $K = 10$, context window 5,000; \\%). LAR and RMR are the configurations of the main text. LAR-M and RMR-M share the candidate companies (all corpus companies, one dictionary), the mapping from (company, year) pairs to filings (exact period-end year, else all of the company's filings), the fallback (whole-corpus dense search when no filing is selected), embeddings, and reranker. They differ in how the pairs are formed: RMR-M matches names and tickers and pairs companies with the years it finds by the rule described under ``Compared Retrieval Methods'' in the main text, whereas LAR-M asks gemini-3.1-flash-lite-preview for the pairs, so the LLM also decides which year belongs to which company. Fallback was used for 21 (RMR-M) and 3 (LAR-M) of the 798 questions. Over CFT, the same filing filter is applied to the flat corpus. Pairs exact: extracted (company, year) pairs equal the gold pairs. Gold in selection: all gold filings among the selected filings. Filings: mean number selected.",
            "lccccccc", "Router & SEH & EC & DR & L4 DR & Pairs exact & Gold in selection & Filings", rows)
        E += [r"\addtocounter{table}{-1}"] + table("(continued) Paired comparisons among the routers (difference in pp, McNemar $p$ unadjusted and questions won/lost for SEH and DR; bootstrap 95\\% CI for EC).",
                   "lccc", "Comparison & $\\Delta$SEH & $\\Delta$DR & $\\Delta$EC CI", prow)
    # S14 independent set
    ip = EXT / "sllm_local" / "v5_indep.parquet"
    if ip.exists():
        x = scores("sllm_local", "indep")
        meta = [json.loads(l) for l in open(ROOT / "independent" / "independent_qa.jsonl")]
        tmap = {q["qid"]: q["type"] for q in meta}
        x = x[x.qid.isin(tmap)].copy(); x["type"] = x.qid.map(tmap)
        names = {"T1": "narrative", "T2": "table", "T3": "indirect identification", "T4": "two filings, relative period"}
        ms = [m for m in ["FDR/CFT", "BM25/CFT", "Hybrid/CFT", "FDR/SDC", "Hybrid/SDC", "HTSR", "LAR", "LAR-M/SDC", "RMR-M/SDC", "RMR/CFT", "Oracle/SDC", "Oracle/CFT"] if m in set(x.method)]
        rows, ind = [], {}
        for m in ms:
            y = x[x.method == m]
            cells = [f"{pct(y.DR.mean())} / {pct(y.SEH.mean())}"] + [f"{pct(y[y.type == t_].DR.mean())} / {pct(y[y.type == t_].SEH.mean())}" for t_ in ["T1", "T2", "T3", "T4"]]
            rows.append(f"{lab(m).replace(' (baseline)', '').replace(', default', ' (validated)' if m == 'HTSR' else '')} & " + " & ".join(cells) + r"\\")
            ind[m] = {"all": (y.DR.mean(), y.SEH.mean()), **{t_: (y[y.type == t_].DR.mean(), y[y.type == t_].SEH.mean()) for t_ in ["T1", "T2", "T3", "T4"]}}
        # representation: anchors present in each corpus
        rep = json.loads((ROOT / "independent" / "representation.json").read_text()) if (ROOT / "independent" / "representation.json").exists() else {}
        nums["indep"] = {"methods": ind, "n": int(x.qid.nunique()), "by_type": x.drop_duplicates("qid").type.value_counts().to_dict(), "representation": rep}
        cnt = x.drop_duplicates("qid").type.value_counts().to_dict()
        E += [r"\section*{Supplementary Table S14. Separate Raw-Filing-Grounded Question Set}", r"\setcounter{table}{13}"] + table(
            f"DR / SEH (\\%) on the separate raw-filing-grounded question set ({x.qid.nunique()} questions grounded in the raw filings: " + ", ".join(f"{names[t_]} {cnt.get(t_, 0)}" for t_ in ["T1", "T2", "T3", "T4"]) +
            "; $K = 10$, context window 5,000; source-aware evidence matching). Questions were generated from the raw HTML by gemini-2.5-flash and checked automatically and by gemini-3.1-pro-preview (Note S4); the expert review (two annotators, seven criteria) has been prepared but not yet carried out, so these results are exploratory. All configurations were fixed before these questions were run. HTSR: validated configuration.",
            "lccccc", "Method & All & Narrative & Table & Indirect & Two filings", rows, size=r"\tiny")
    # S15 chunk size
    cp = EXT / "sllm_local" / "v5_chunk.parquet"
    if cp.exists():
        x = rp(cp); x = x[(x.K == 10) & x.qid.isin(val_ids())]
        stt = json.loads((EXT / "sllm_local" / "v5_chunk_stats.json").read_text())["stats"]
        rows, ch = [], {}
        for (size, m), y in x.groupby(["size", "method"]):
            l2 = y[y.level == 2]
            rows.append(f"{size:,} / {int(y.overlap.iloc[0])} & {m} & {pct(y.DR.mean())} & {pct(y.SEH.mean())} & {pct(y.SEH_del.mean())} & {pct(l2.SEH_del.mean())} & {y.ctx_tokens.mean():,.0f}\\\\")
            ch[f"{size}|{m}"] = {"DR": y.DR.mean(), "SEH": y.SEH.mean(), "SEH_del": y.SEH_del.mean(), "L2_SEH_del": l2.SEH_del.mean(), "tok": y.ctx_tokens.mean()}
        nums["chunk"] = {"methods": ch, "stats": stt}
        E += [r"\section*{Supplementary Table S15. Chunk Size}", r"\setcounter{table}{14}"] + table(
            "Chunk size (characters / overlap) on the held-out questions (sLLM/Local, $K = 10$; \\%). SEH with the 5,000-character windows and on the delivered chunks only, and delivered SEH on the L2 (table/numeric) questions; context tokens: reranker (WordPiece) tokens of the top-10 chunks. The reranker reads at most 512 tokens (query and chunk); share of SDC chunks longer than 510 tokens: " +
            ", ".join(f"{int(k):,} characters {100*v['share_over_510_tokens']:.0f}\\%" for k, v in stt.items()) + ". HTSR: validated configuration; RMR as in the main text.",
            "llccccr", "Chunk & Method & DR & SEH & SEH deliv. & L2 SEH deliv. & Context tokens", rows)
    # S16 cluster bootstrap
    rows = []
    t = nums["tests"]
    for m in [m for m in t if m in LABEL or m.startswith("HTSR")]:
        if "clo" not in t[m]["SEH"]:
            continue
        rows.append(f"{lab(m)} & {t[m]['SEH']['gain']:+.1f} [{t[m]['SEH']['clo']:+.1f}, {t[m]['SEH']['chi']:+.1f}] & {t[m]['DR']['gain']:+.1f} [{t[m]['DR']['clo']:+.1f}, {t[m]['DR']['chi']:+.1f}]\\\\")
    E += [r"\section*{Supplementary Table S16. Company-Clustered Confidence Intervals}", r"\setcounter{table}{15}"] + table(
        "Differences from FDR over the CFT (pp) with 95\\% CIs from a paired cluster bootstrap that resamples companies (each question is assigned to the company of its first gold filing, so a cross-company L4 question is counted in the cluster of its first company; 2,000 resamples, seed 0), which allows for dependence among questions drawn from the same company's filings (sLLM/Local, $K = 10$).",
        "lcc", "Method & $\\Delta$SEH [95\\% CI] & $\\Delta$DR [95\\% CI]", rows)
    E += v6_integrity(d, nums)
    return {"main": E, "S2": P["S2"]}


def v6_integrity(d, nums):
    """S18: the 799 records as generated, the 798-question benchmark (defective record excluded), and a
    deduplication sensitivity check. Uses the unfiltered scores so that the 799-question results stay traceable."""
    d = scores("sllm_local", exclude=False)
    import re
    from rescore import load_qas
    qa = load_qas("sllm_local")
    n = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
    groups = {}
    for qid, (q, sp) in qa.items():
        if sp == "bench":
            groups.setdefault(n(q["query"]), []).append(qid)
    dup = {k: sorted(v) for k, v in groups.items() if len(v) > 1}
    # resolution by comparing the six records (Note S5): KHC L4_000065 uses the filing for the fiscal year ended 3 Jan 2016 and
    # answers with the fiscal-2015 change ($19 million) for a question about 2016 -> defective; Dexcom: identical records;
    # NVIDIA: the same fact (fiscal 2024 income tax) from two filings (the FY2025 10-K as comparative), consistent answers
    defective = {"0001637459-16-000100_L4_000065_59038f68"}
    drop_dedup = set(defective)
    for k, v in dup.items():
        if not set(v) & defective:
            drop_dedup.add(v[-1])
    meths = ["FDR/CFT", "Hybrid/CFT", FINAL, "LAR", "RMR", "LAR-M/SDC", "RMR-M/SDC", "Oracle/SDC"]
    rows, out = [], {}
    for m in meths:
        x = d[d.method == m]
        a, b, c = x, x[~x.qid.isin(defective)], x[~x.qid.isin(drop_dedup)]
        name = "HTSR over SDC, validated" if m == FINAL else lab(m).replace(" (baseline)", "")
        rows.append(f"{name} & {pct(a.SEH.mean())} / {pct(a.DR.mean())} & {pct(b.SEH.mean())} / {pct(b.DR.mean())} & {pct(c.SEH.mean())} / {pct(c.DR.mean())}\\\\")
        out[m] = {"799": (a.SEH.mean(), a.DR.mean()), str(len(b)): (b.SEH.mean(), b.DR.mean()), str(len(c)): (c.SEH.mean(), c.DR.mean())}
    lm = d[d.method == "LAR-M/SDC"].set_index("qid").sort_index(); rm = d[d.method == "RMR-M/SDC"].set_index("qid").reindex(lm.index)
    keep = ~lm.index.isin(drop_dedup)
    p_seh = mcnemar(rm.SEH.values[keep], lm.SEH.values[keep])[0]; p_dr = mcnemar(rm.DR.values[keep], lm.DR.values[keep])[0]
    nums["integrity"] = {"duplicates": dup, "defective": sorted(defective), "dropped_dedup": sorted(drop_dedup), "methods": out,
                         "larm_vs_rmrm_dedup_p": {"SEH": p_seh, "DR": p_dr}}
    nd = 799 - len(drop_dedup)
    return [r"\section*{Supplementary Table S18. Benchmark Integrity: Duplicated Question Texts}", r"\setcounter{table}{17}"] + table(
        f"SEH / DR (\\%) on the 799 records as generated (the benchmark of the earlier manuscript version), on the 798-question benchmark of the main text (the defective record excluded), and with each duplicated question text counted once ({nd} questions; sLLM/Local, $K = 10$). Three question texts occur twice among the 799 records (Note S5). Two Dexcom records are identical (same filing, anchors, and answer). Two NVIDIA records ask for the fiscal 2024 income tax expense and give the same figure from two filings (the fiscal 2024 10-K and, as a comparative, the fiscal 2025 10-K). Two Kraft Heinz records ask about valuation-allowance changes in 2016; one of them takes the filing for the fiscal year ended 3 January 2016 and answers with the change that the filing reports for fiscal 2015, a labelling error caused by a 52/53-week fiscal year that ends in early January, which the audit did not catch. Correcting it would reproduce the other Kraft Heinz record, so it is excluded from every reported result. LAR-M versus RMR-M on the {nd} questions: SEH $p = {p_seh:.2f}$, DR $p = {p_dr:.2f}$ (McNemar).",
        "lccc", f"Method & 799 records & benchmark (798) & deduplicated ({nd})", rows)



if __name__ == "__main__":
    main()
