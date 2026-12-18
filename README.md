# Structure-Aware Evidence Retrieval over SEC 10-K Filings

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25095963.svg)](https://doi.org/10.5281/zenodo.25095963)

Code for the paper **"Structure-Aware Evidence Retrieval over SEC 10-K Filings: Content and Metadata Routing for Financial Question Answering"** (Suhyun Cho, Seunga Venus Jin, Jihoi Park, Suwhan Cha).

The paper compares retrieval routes over 913 Nasdaq-100 10-K filings (fiscal years 2016–2025) on a 798-question benchmark:

| Method | Description |
|---|---|
| **FDR** | flat dense retrieval over all chunks, with cross-encoder reranking |
| **HTSR** | two-stage hierarchical retrieval: summary index → filings → chunks |
| **LAR** | LLM-assisted routing: an LLM extracts (company, fiscal year) and retrieval is restricted to those filings |
| **RMR** | rule-based metadata routing (ticker / company name and year rules) |
| **Oracle** | retrieval inside the gold filing(s) |

Two corpora are compared: **CFT** (cleaned full text, `cleaned_full`) and **SDC** (structured document corpus, `contents_all`).
Metrics: document recall (DR), strict evidence hit (SEH) and evidence coverage (EC) at K = 10, plus end-to-end answer accuracy judged by LLMs.

## Repository layout

```
src/                 retrieval and evaluation package
  config*.py         settings: question set (sLLM / LLM) x embedder (local / Gemini)
  paths.py           data, cache and result locations (overridable by environment variables)
  corpus/            corpus construction and chunking (CFT, SDC, summary index)
  embedding/         local (jina-embeddings-v2) and Gemini embedders
  index/             FAISS indexes
  method/            method1 = FDR, method2 = HTSR, method4 = LAR, method5 = Oracle
  evaluation/        QA loading, metrics, evaluation runner
  reranker.py        cross-encoder reranker (bge-reranker-base)
main.py              run the evaluation for one configuration
paper/
  experiments/       every experiment reported in the paper
  analysis/          statistics and LaTeX table generation
  figures/           figure generation
  independent/       separate raw-filing question set (120 questions)
  ESM_2.csv          list of the 913 filings
scripts/prepare_data.py  rebuilds the filing folders (structured corpus + SEC EDGAR HTML)
scripts/run_all.sh   runs the full pipeline in order
data/                question sets and ticker map (filings go here)
results/paper/       per-question results of the reported experiments
```

## Installation

Python 3.11 and a CUDA GPU (experiments were run on one RTX 3090 Ti, 24 GB).

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...        # Gemini embeddings, LAR routing, generation and judging
```

## Data

| What | Where |
|---|---|
| 10-K filings: metadata and structured content (SDC source), 913 filings | Lucy SEC 10-K Structured Corpus, https://doi.org/10.57967/hf/12538 |
| Raw filing HTML (CFT source) | SEC EDGAR, downloaded by `scripts/prepare_data.py` |
| Question sets, ticker map | this repository, `data/` |
| Separate raw-filing question set (120 questions) | this repository, `paper/independent/` |
| Per-question results of the reported experiments | this repository, `results/paper/` |

Rebuild the filing folders from the structured corpus and SEC EDGAR (about 3.4 GB of HTML; SEC asks for a User-Agent with contact details):

```bash
# download and extract Lucy-SEC-10K-Structured-Corpus.zip from https://doi.org/10.57967/hf/12538
python scripts/prepare_data.py all --archive-dir /path/to/extracted --user-agent "Your Name you@example.com"
```

The chunked corpora (CFT `cleaned_full`, SDC `contents_all`, and the summary index) are built from these folders on first use and
cached in `cache/`. See `data/README.md` for the layout. Locations can be changed with environment variables:

| Variable | Default | Content |
|---|---|---|
| `SEC10K_DATA_DIR` | `data/` | filings, benchmark files, ticker map |
| `SEC10K_CACHE_DIR` | `cache/` | chunked corpora, embeddings, FAISS indexes |
| `SEC10K_RESULTS_DIR` | `results/` | per-run results of `main.py` |
| `SEC10K_PAPER_RESULTS` | `results/paper/` | outputs of `paper/` scripts |

## Reproducing the paper

```bash
bash scripts/run_all.sh
```

The script runs, in order: the main retrieval runs for the four settings, per-question scoring, RMR / BM25 / hybrid baselines,
validation-set selection of the HTSR configuration, the separate question set, evidence scoring, end-to-end QA, the chunk-size
study, latency, parsing validation, and finally the tables (`paper/analysis/make_tables.py`) and figures.

Single steps can be run on their own, for example:

```bash
python paper/experiments/run_main.py --setting sllm_local        # main runs (prints the run id)
python paper/experiments/rescore.py --settings sllm_local        # SEH / EC per question
python paper/analysis/make_tables.py                             # LaTeX tables of the paper
python paper/experiments/test_evidence.py                        # unit tests of the evidence matcher
```

The tables can be regenerated from the released per-question results without rerunning retrieval:
`python paper/analysis/make_tables.py`.

Notes

- `run_main.py` stores the main runs under the run ids of the reported runs (`paper/analysis/runs.json`), which the later
  scripts read. Run ids and corpus file names do not depend on where the data are stored.
- Results that depend on hosted models (Gemini) may vary with model versions.

## Citation

Code archive: https://doi.org/10.5281/zenodo.25095963
Structured corpus: https://doi.org/10.57967/hf/12538

```bibtex
@article{cho2026sec10k,
  title   = {Structure-Aware Evidence Retrieval over SEC 10-K Filings: Content and Metadata Routing for Financial Question Answering},
  author  = {Cho, Suhyun and Jin, Seunga Venus and Park, Jihoi and Cha, Suwhan},
  year    = {2026}
}

@software{cho2026sec10k_code,
  title   = {Code for "Structure-Aware Evidence Retrieval over SEC 10-K Filings"},
  author  = {Cho, Suhyun and Jin, Seunga Venus and Park, Jihoi and Cha, Suwhan},
  year    = {2026},
  version = {v1.0.0},
  doi     = {10.5281/zenodo.25095963},
  url     = {https://doi.org/10.5281/zenodo.25095963}
}
```

## License

Code: MIT (see `LICENSE`). The SEC filings themselves are public documents available from SEC EDGAR.
The structured corpus is distributed under the terms stated on its dataset page.
