"""Fig. 3 (configurations × metrics, FDR vs HTSR) and Fig. 4 (DR vs budget K) from the final runs.

  python paper/figures/fig_results.py      (run ids: paper/analysis/runs.json)
Uses DejaVu Sans throughout so that decimal points print correctly.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import PAPER_RESULTS, RESULTS_DIR  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT / "experiments"))
from evidence import EXCLUDED_QIDS  # noqa: E402
RES = RESULTS_DIR
RUNS = json.loads((ROOT / "analysis" / "runs.json").read_text())   # {"sLLM/Local": run_id, ...}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#6b7280", "axes.labelcolor": "#1f2937",
                     "xtick.color": "#374151", "ytick.color": "#374151"})
COL = {"FDR": "#2a78d6", "HTSR": "#eb6834", "LAR": "#1baf7a", "RMR": "#8b5cf6", "Oracle": "#6b7280"}
MK = {"FDR": "o", "HTSR": "s", "LAR": "D", "RMR": "v", "Oracle": "^"}
SEL = {"FDR": ("cleaned_full", "rerank"), "HTSR": ("method2[contents_all]", "s1=rerank|s2=rerank"),
       "LAR": ("method4[contents_all]", "rerank"),
       "Oracle": ("method5[contents_all]", "default")}
MET = [("SEH", "must_include_strict_hit"), ("EC", "must_include_hit_ratio"), ("DR", "doc_hit_strict")]


def load(run, K=None, ctx=5000):
    df = pd.read_parquet(RES / run / "records.parquet",
                         columns=["corpus", "rerank", "K", "ctx_expansion", "qid", *[c for _, c in MET]])
    d = df[(df.ctx_expansion == ctx) & ~df.qid.isin(EXCLUDED_QIDS)]   # 798-question benchmark (Note S5)
    return d if K is None else d[d.K == K]


def fig3():
    """From analysis/out/v5_numbers.json (evidence matching of evidence.py); FDR, HTSR (default), LAR, RMR in every configuration.
    Drawn at text width (5.2 in) so that the printed text is 7-8 pt. Filled marker: significant difference from FDR
    (McNemar p < .05 for SEH and DR; bootstrap 95% CI excluding zero for EC); open marker and 'ns': not significant."""
    grid = json.loads((ROOT / "analysis" / "out" / "v5_numbers.json").read_text())["grid"]
    cfgs = [c for c in ["sLLM/Local", "LLM/Local", "sLLM/Gemini", "LLM/Gemini"] if c in grid]
    meths = [("FDR", "FDR/CFT"), ("HTSR", "HTSR"), ("LAR", "LAR"), ("RMR", "RMR")]
    off = {"FDR": 0.24, "HTSR": 0.08, "LAR": -0.08, "RMR": -0.24}
    plt.rcParams.update({"font.size": 7.5})
    fig, axes = plt.subplots(1, 3, figsize=(5.2, 2.75), sharey=True)
    for j, (m, _) in enumerate(MET):
        ax = axes[j]
        for i, c in enumerate(cfgs):
            S, T = grid[c]["summary"], grid[c]["tests"]
            y = len(cfgs) - 1 - i
            base = S["FDR/CFT"][m]
            ax.axhspan(y - 0.36, y + 0.36, color="#f3f4f6", zorder=0, lw=0)
            for name, key in meths:
                if key not in S:
                    continue
                v = S[key][m]
                ax.plot([base, v], [y + off[name]] * 2, color="#d1d5db", lw=0.8, zorder=1)
                sig = True
                if key in T:
                    t = T[key][m]
                    sig = (t["p"] < 0.05) if m != "EC" else (t["lo"] > 0 or t["hi"] < 0)
                ax.scatter([v], [y + off[name]], s=26, marker=MK[name], zorder=3, lw=0.9,
                           color=COL[name] if sig else "white", edgecolor=COL[name] if not sig else "white")
                if not sig:
                    ax.text(v + 2.0, y + off[name], "ns", va="center", fontsize=7, color="#374151", fontweight="bold")
        ax.set_xlim(0, 108); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_title(m, fontsize=8.5, color="#1f2937")
        ax.tick_params(labelsize=7)
        ax.grid(axis="x", color="#e5e7eb", lw=0.6); ax.set_axisbelow(True)
        ax.set_xlabel("% of questions" if m != "EC" else "% of evidence (mean)", fontsize=7.5)
    axes[0].set_yticks(range(len(cfgs))); axes[0].set_yticklabels(cfgs[::-1], fontsize=7.5)
    hs = [plt.Line2D([], [], marker=MK[n], ls="", color=COL[n], label=l) for n, l in
          [("FDR", "FDR over CFT (baseline)"), ("HTSR", "HTSR"), ("LAR", "LAR"), ("RMR", "RMR")]]
    hs.append(plt.Line2D([], [], marker="o", ls="", color="white", markeredgecolor="#374151", label="ns: not significant"))
    fig.legend(handles=hs, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=7, handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(ROOT / "Fig3.pdf", bbox_inches="tight"); fig.savefig(ROOT / "figures" / "Fig3_preview.png", dpi=200, bbox_inches="tight")


def fig4():
    cfgs = [c for c in RUNS if c.startswith("sLLM")]
    fig, axes = plt.subplots(1, len(cfgs), figsize=(3.6 * len(cfgs), 2.7), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, cfgs):
        d = load(RUNS[c])
        ends = []
        for name, (corp, rr) in SEL.items():
            s = d[(d.corpus == corp) & (d.rerank == rr)].groupby("K")["doc_hit_strict"].mean() * 100
            ext = PAPER_RESULTS / c.lower().replace("/", "_") / "lar.parquet"   # LAR run separately (extra_eval.py)
            if s.empty and name == "LAR" and ext.exists():
                e = pd.read_parquet(ext); s = e[e.ctx == 5000].groupby("K")["DR"].mean() * 100
            if s.empty:
                continue
            ax.plot(s.index, s.values, marker=MK[name], color=COL[name], lw=2, ms=5, mec="white", mew=0.6)
            ends.append([s.values[-1], name, s.index[-1]])
        rp = PAPER_RESULTS / c.lower().replace("/", "_") / "v4_rmr.parquet"
        if rp.exists():
            e = pd.read_parquet(rp); s = e.groupby("K")["DR"].mean() * 100
            ax.plot(s.index, s.values, marker=MK["RMR"], color=COL["RMR"], lw=2, ms=5, mec="white", mew=0.6)
            ends.append([s.values[-1], "RMR", s.index[-1]])
        ends.sort()
        for i in range(1, len(ends)):            # keep end labels >= 6 points apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 6)
        for y, name, x in ends:
            ax.text(x + 0.8, y, name, va="center", fontsize=7, color="#1f2937")
        ax.set_xticks([1, 3, 5, 10, 20, 30]); ax.set_xlim(0, 36); ax.set_ylim(0, 105)
        ax.set_xlabel("retrieval budget K (chunks)"); ax.set_ylabel("DR (%)"); ax.set_title(c, fontsize=9)
        ax.grid(axis="y", color="#e5e7eb", lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ROOT / "FigS1.pdf", bbox_inches="tight"); fig.savefig(ROOT / "figures" / "FigS1_preview.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    fig3(); fig4(); print("Fig3.pdf, FigS1.pdf")
