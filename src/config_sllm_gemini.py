"""
Global configuration: paths, models, retrieval and evaluation settings.
"""
import os
from pathlib import Path
import torch

# -----------------------------
# Paths
# -----------------------------
from .paths import CACHE_DIR, DATA_DIR, RESULTS_DIR
from .paths import FILINGS_DIR as ROOT_DIR
QA_DIR = DATA_DIR / "qa_validation_v3_moved_llm_check_hc"
TICKER_MAP_PATH = DATA_DIR / "company_tickers.json"

# -----------------------------
# Retrieval settings
# -----------------------------
K_LIST = [1, 3, 5, 10, 20, 30]
CHUNK_CHAR_LIMIT = 2000
CHUNK_CHAR_OVERLAP = 300

# -----------------------------
# Embedding / Reranker
# -----------------------------
EMBED_MODEL_NAME_OR_PATH = "gemini-embedding-001"
# Gemini example: "gemini-embedding-001" or "models/gemini-embedding-001"
# (names starting with "gemini-", "models/gemini-" or "text-embedding-" use the Gemini API)
# Model name and max length are part of the corpus (jsonl) cache hash, so changing them
# re-scans and stores the corpus separately (keeps experiment bundles apart).
EMBED_MAX_LENGTH = 2048
# summaries_kp rows hold a whole summary/key-point list (no sliding window) and are close to
# 1024 tokens, so they use a smaller batch size.
EMBED_BATCH_SIZE = 4
EMBED_BATCH_SIZE_SUMMARIES_KP = 2
RERANK_MODEL_NAME_OR_PATH = "BAAI/bge-reranker-base"

# -----------------------------
# Gemini Embedding API (e.g. gemini-embedding-001)
# -----------------------------
# Key lookup order: GEMINI_API_KEY env var, then GOOGLE_API_KEY env var.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
# Export to the environment so that genai.Client() without arguments picks it up.
if GEMINI_API_KEY:
    os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY
    os.environ.setdefault("GOOGLE_API_KEY", GEMINI_API_KEY)
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
# Gemini API batch size, retries and timeout
GEMINI_EMBED_BATCH_SIZE = 100  # batchEmbedContents limit is 100
GEMINI_EMBED_TIMEOUT = 120
GEMINI_EMBED_MAX_RETRIES = 6
# Matryoshka output dimension (None = model default 3072). 768/1536/3072 recommended.
GEMINI_EMBED_OUTPUT_DIM: "int | None" = 3072
# Task types: RETRIEVAL_DOCUMENT for documents, RETRIEVAL_QUERY (or QUESTION_ANSWERING) for queries.
GEMINI_EMBED_TASK_TYPE_DOC = "RETRIEVAL_DOCUMENT"
GEMINI_EMBED_TASK_TYPE_QUERY = "RETRIEVAL_QUERY"
# Cost estimate: gemini-embedding-001 = $0.15 per 1M input tokens (paid tier)
GEMINI_EMBED_USD_PER_1M_TOKENS = 0.15

# Device: cuda if available, otherwise cpu. Override with SEC10K_DEVICE=cuda|cpu
# (forcing cuda surfaces initialization errors instead of silently falling back to CPU).
_DEVICE_ENV = os.environ.get("SEC10K_DEVICE", "").strip().lower()
if _DEVICE_ENV in ("cuda", "cpu"):
    DEVICE = _DEVICE_ENV
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"
DTYPE = torch.float16 if (DEVICE == "cuda") else torch.float32


def log_device_banner() -> None:
    """Print which device embeddings run on."""
    avail = torch.cuda.is_available()
    print(
        f"[device] DEVICE={DEVICE!r}  torch.cuda.is_available()={avail}  "
        f"torch={torch.__version__}  cuda_build={getattr(torch.version, 'cuda', None)}"
    )
    if DEVICE == "cpu" and _DEVICE_ENV not in ("cpu",):
        print(
            "[device] To use the GPU, update the NVIDIA driver or install a PyTorch wheel "
            "that matches this machine's CUDA/driver version "
            "(e.g. when the log reports 'driver is too old')."
        )

# -----------------------------
# Batch mode (avoids OOM)
# -----------------------------
RAG_BATCH_MODE = True
BATCH_ACCESSION_LIMIT = 50
BATCH_ACCESSION_SEED = 7
BATCH_MAX_CHUNKS_PER_FILING = None

# -----------------------------
# Evaluation
# -----------------------------
MAX_Q = None  # None = all questions, otherwise the first N
RERANK_TOPN = 50
QUERY_EMBED_BATCH_SIZE = 256
QUERY_MAX_LENGTH = 1024
# Cache query embeddings in results/<run_id>/query_embeddings.npz to skip re-encoding.
QUERY_EMBED_DISK_CACHE = True

# Method 2 knobs
M2_TOP_SUMM_CHUNKS = 100
M2_TOP_DOCS = 60
M2_RR_TOPN_S1 = 50
M2_RR_TOPN_S2 = 50

# Method 1 / 2 corpora
M1_CORPUS_LIST = ["contents_allowed", "contents_all", "cleaned_full"]
M2_CORPUS_LIST = ["contents_allowed", "contents_all"]

# Method 3: M2 + second-stage XBRL retrieval fused with RRF (disabled)
M3_CORPUS_LIST: list = []  # empty list = disabled
M3_TOP_XBRL = 50
M3_RRF_K = 60

# Method 4: LLM-extracted (company, year) -> retrieve within the matching filing
M4_CORPUS_LIST = ["contents_allowed", "contents_all"]
M4_TOP_SUMM_CHUNKS = 300
M4_LLM_URL = os.environ.get("SEC10K_SLLM_URL", "http://localhost:8000/v1/chat/completions")
M4_LLM_TEMPERATURE = 0
M4_LLM_TIMEOUT = 120
# LLM used by M4.
#  - None  -> local sLLM server (M4_LLM_URL)
#  - other -> Gemini API via google-genai SDK (e.g. "gemini-2.5-flash", "gemini-2.0-flash"),
#    using GEMINI_API_KEY (same key as the Gemini Embedding section above).
M4_LLM_MODEL = "gemini-3.1-flash-lite-preview"

# Method 5: gold doc_id given (doc-known); retrieve only within that filing
# - base: dense-only (use_rerank=False)
# - default: dense + rerank (use_rerank=True)
M5_CORPUS_LIST = ["contents_allowed", "contents_all", "cleaned_full"]

# QA sampling
SAMPLE_PER_LEVEL = 200
SHUFFLE_BEFORE_SAMPLE = True

# Context expansion: extend each retrieved chunk by N chars on both sides within the same Item.
# 0 = no expansion; other values are the expansion size per side (chars).
# Cost of the ctx_expansion stage grows with (#combinations x #sizes).
CONTEXT_EXPANSION_SIZES = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]

# Fuzzy match (must_include)
NORMALIZE_REMOVE_SPACES = True
NORMALIZE_LOWER = True

# Error analysis: also save rows that miss at this K to records_errors.* (None = disabled)
ERROR_ANALYSIS_K = 30

# Evaluation checkpoints per M1 corpus / M2 combination / M4 / ctx_expansion unit.
# Re-running with the same run_id skips finished units (--no-cache resets them).
EVAL_CHECKPOINT = True


def ensure_dirs():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
