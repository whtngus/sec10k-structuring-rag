"""Run the main experiment of the paper (src.evaluation.run_evaluation) for one setting.

A setting selects the question set (sLLM- or LLM-generated) and the embedder (local jina or
Gemini) via src/config_<setting>.py. Methods FDR (CFT and SDC), HTSR, LAR and the oracle
(gold filing given) are evaluated; results go to results/<run_id>/, where run_id is the paper's run id
for the setting (paper/analysis/runs.json), which the later scripts read. With --max-q (a test run) the
run id is a hash of the configuration instead. The LAR routing LLM is gemini-3.1-flash-lite-preview in all settings.

  python paper/experiments/run_main.py --setting sllm_local
"""
import argparse, importlib, json, sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_ROOT))
CONFIGS = {"sllm_local": "config_sllm_local", "llm_local": "config_llm_local",
           "sllm_gemini": "config_sllm_gemini", "llm_gemini": "config_llm_gemini"}
LAR_MODEL = "gemini-3.1-flash-lite-preview"

ap = argparse.ArgumentParser()
ap.add_argument("--setting", required=True, choices=list(CONFIGS))
ap.add_argument("--max-q", type=int, default=None, help="limit the number of questions (for testing)")
a = ap.parse_args()

import src
cfg = importlib.import_module(f"src.{CONFIGS[a.setting]}")
cfg.M4_LLM_MODEL = LAR_MODEL
if "jina" in cfg.EMBED_MODEL_NAME_OR_PATH:
    cfg.EMBED_BATCH_SIZE, cfg.EMBED_BATCH_SIZE_SUMMARIES_KP = 8, 8  # affects speed only
# The paper compares contents_all (SDC) and cleaned_full (CFT) only; contents_allowed is skipped.
cfg.M1_CORPUS_LIST = ["contents_all", "cleaned_full"]
cfg.M2_CORPUS_LIST = ["contents_all"]
cfg.M4_CORPUS_LIST = ["contents_all"]
cfg.M5_CORPUS_LIST = ["contents_all", "cleaned_full"]
if a.max_q:
    cfg.MAX_Q = a.max_q
sys.modules["src.config"] = cfg
src.config = cfg

from src.evaluation import run_evaluation
from src.result import run_id_from_config, result_dir

RUNS = json.loads((SRC_ROOT / "paper" / "analysis" / "runs.json").read_text())
RUN_KEY = {"sllm_local": "sLLM/Local", "llm_local": "LLM/Local", "sllm_gemini": "sLLM/Gemini", "llm_gemini": "LLM/Gemini"}
rid = run_id_from_config() if a.max_q else RUNS[RUN_KEY[a.setting]]
print(f"setting={a.setting} run_id={rid} dir={result_dir(rid)} cache={cfg.CACHE_DIR} embed={cfg.EMBED_MODEL_NAME_OR_PATH} lar={cfg.M4_LLM_MODEL}")
df = run_evaluation(use_cache=True, run_id=rid,
                    run_description=f"Main experiment {a.setting}, LAR={LAR_MODEL}")
m = df[(df.K == 10) & (df.ctx_expansion == 5000)]
print(m.groupby(["corpus", "rerank"])[["must_include_strict_hit", "must_include_hit_ratio", "doc_hit_strict"]].mean().mul(100).round(2).to_string())
if "llm_error" in df:
    m4 = df[df.corpus.str.startswith("method4") & (df.K == 10) & (df.ctx_expansion == 0)]
    print("LAR LLM error rows:", int((m4.llm_error.fillna("").astype(str).str.len() > 0).sum()), "/", len(m4))
print("RUN_ID", a.setting, rid)
