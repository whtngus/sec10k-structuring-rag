"""Filesystem locations used by the package and the paper scripts.

Every location can be overridden with an environment variable; the defaults
are folders inside the repository.

  SEC10K_DATA_DIR       raw filings, benchmark files, ticker map   (default: data/)
  SEC10K_CACHE_DIR      chunked corpora, embeddings, FAISS indexes (default: cache/)
  SEC10K_RESULTS_DIR    per-run results written by main.py         (default: results/)
  SEC10K_PAPER_RESULTS  outputs of the paper experiments           (default: results/paper/)
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("SEC10K_DATA_DIR", REPO_ROOT / "data")).resolve()
FILINGS_DIR = DATA_DIR / "2016-2025 Nasdaq 100 10-K"
CACHE_DIR = Path(os.environ.get("SEC10K_CACHE_DIR", REPO_ROOT / "cache")).resolve()
RESULTS_DIR = Path(os.environ.get("SEC10K_RESULTS_DIR", REPO_ROOT / "results")).resolve()
PAPER_RESULTS = Path(os.environ.get("SEC10K_PAPER_RESULTS", RESULTS_DIR / "paper")).resolve()
