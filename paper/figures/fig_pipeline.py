"""Fig. 1: end-to-end pipeline flow diagram (sources, CFT and SDC corpora, QA benchmark and validation, separate
question set, indices, retrieval methods, evidence-aware metrics).

Drawn at text width (5.15 in) so that the printed text is 7.0-7.8 pt.
  python paper/figures/fig_pipeline.py      -> paper/Fig1.pdf, paper/figures/Fig1_preview.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
TITLE, BODY = 7.8, 7.0
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": BODY, "pdf.fonttype": 42})
W, H = 5.15, 3.95
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 112); ax.set_ylim(0, 100); ax.axis("off")
INK, MUT = "#1f2937", "#374151"
C = {"src": "#e5e7eb", "cft": "#dbeafe", "sdc": "#dcfce7", "qa": "#fef3c7", "ret": "#ede9fe", "met": "#fee2e2"}


def box(x, y, w, h, title, body, col, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=col, ec=INK, lw=0.7,
                                ls=(0, (4, 2)) if dashed else "-"))
    ax.text(x + w / 2, y + h - 1.2, title, ha="center", va="top", fontweight="bold", color=INK, fontsize=TITLE,
            linespacing=1.1)
    nt = title.count("\n") + 1
    ax.text(x + w / 2, y + h - 1.6 - 3.0 * nt, body, ha="center", va="top", color=MUT, fontsize=BODY, linespacing=1.22)


def arr(x1, y1, x2, y2, txt=None, dy=1.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=0.7, color=INK))
    if txt:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, txt, ha="center", fontsize=BODY - 0.4, color=MUT, style="italic")


# column 1: source
box(0.6, 58, 15.4, 40, "SEC\nEDGAR", "913 10-K\nfilings of\nNasdaq-100\ncompanies,\nperiod-end\nyears\n2016–2025\n(raw filing\nHTML; Inline\nXBRL where\ntagged)", C["src"])
box(0.6, 1, 15.4, 52, "Separate\nquestion\nset", "120 questions\nfrom raw\nfiling HTML\n(narrative,\ntable, indirect\ncompany, two\nfilings with\nrelative\nperiods);\nLLM-written,\nLLM-checked\n(exploratory);\nsame retrieval\nand metrics", C["qa"], dashed=True)
arr(8.3, 58, 8.3, 53)
# column 2: two corpora built from the same filings
box(19.5, 72, 28, 26, "Flat corpus (CFT)", "drop non-content nodes\nstrip XBRL wrappers\ntables → Markdown text\nNFKC, whitespace repair\nfixed-size chunks:\n2,000 chars, 300 overlap",
    C["cft"], dashed=True)
box(19.5, 1, 28, 66, "Structured\ncorpus (SDC)",
    "heading levels from\nfont size\n\nItem boundaries: regex,\nLLM over bold spans,\nvision classifier;\nLLM adjudicates\n\ntable cells: value,\nposition, row/col span,\nstyle, XBRL facts\n\nimage captions,\ncross-references\n\nItem and document\nsummaries + key phrases\n(gemini-2.5-flash)",
    C["sdc"])
arr(16, 80, 19.5, 85); arr(16, 66, 19.5, 40)
# column 3: benchmark, validation, indices
box(51.5, 70, 28, 28, "QA benchmark", "generated from CFT only\nGemma-3-27B-IT (main),\nClaude Sonnet 4\n(robustness)\nL1 one span · L2 table\nL3 two spans, one filing\nL4 two filings", C["qa"])
arr(47.5, 85, 51.5, 85)
box(51.5, 33, 28, 33, "Validation", "rules (schema, quote ⊑\ncontext, anchor ⊑ quote,\ncompany and year)\n1,431 → LLM anchor\ncheck → 1,356\naudit (3 domain experts)\n→ 1,230 retained\ntest 799 → 798 (1 invalid)\nheld-out 431 → 427\n(4 overlapping)", C["qa"])
arr(65.5, 70, 65.5, 66)
box(51.5, 1, 28, 30, "Indices", "dense (jina-v2 or\ngemini-embedding-001):\nCFT chunks, SDC chunks,\nSDC summary index\nsparse: BM25\nreranker:\nbge-reranker-base", C["ret"])
arr(47.5, 40, 51.5, 20); arr(47.5, 15, 51.5, 12)
# column 4: retrieval and metrics
box(83.5, 35, 28, 63, "Retrieval", "FDR: flat top-K over\nCFT or SDC chunks\n(BM25, hybrid variants)\n\nHTSR: summaries →\ncandidate filings →\ntheir chunks\n\nLAR: LLM maps question\nto company and year\n\nRMR: same, by company\ndictionary and year rule\n\nLAR-M, RMR-M: same\ncandidates, filing map,\nfallback; pairs from\nthe LLM or by rule\n\nOracle: gold filing given",
    C["ret"])
box(83.5, 1, 28, 31, "Evidence-aware\nmetrics", "DR: all gold filings\nin top-K\nSEH: every anchor found\nin its source filing\nEC: share of anchors\nfound", C["met"])
arr(79.5, 50, 83.5, 60); arr(79.5, 16, 83.5, 45); arr(97.5, 35, 97.5, 32)
PAPER = Path(__file__).resolve().parents[1]
fig.savefig(PAPER / "Fig1.pdf"); fig.savefig(PAPER / "figures" / "Fig1_preview.png", dpi=220)
