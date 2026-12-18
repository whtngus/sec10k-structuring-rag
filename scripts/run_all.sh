#!/usr/bin/env bash
# Reproduces every experiment, table and figure of the paper, in order.
#
#   bash scripts/run_all.sh            # from the repository root
#
# Requirements: one CUDA GPU (24 GB was used), the data described in data/README.md,
# and GEMINI_API_KEY in the environment (Gemini embeddings, LAR routing, question
# generation for the separate set, end-to-end generation and judging).
# Outputs go to results/ (override with SEC10K_RESULTS_DIR); a log is kept in
# results/paper/run_all.log. Each step is logged as DONE or FAIL and the script
# continues with the next step.
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PYTHON:-python}
X=paper/experiments
A=paper/analysis
OUT=${SEC10K_PAPER_RESULTS:-${SEC10K_RESULTS_DIR:-results}/paper}
mkdir -p "$OUT"; LOG=$(cd "$OUT" && pwd)/run_all.log
mkdir -p "$OUT"

step() {
  echo "=== $(date '+%F %T') START $*" | tee -a "$LOG"
  if "$PY" "$@" >> "$LOG" 2>&1; then echo "=== $(date '+%F %T') DONE $*" | tee -a "$LOG"
  else echo "=== $(date '+%F %T') FAIL $*" | tee -a "$LOG"; fi
}
run_id() {  # run id printed by run_main.py for a setting
  grep -a "^RUN_ID $1 " "$LOG" | tail -1 | awk '{print $3}'
}

# 1. Main retrieval runs: FDR, HTSR, LAR and Oracle on both corpora, four settings.
for S in sllm_local llm_local sllm_gemini llm_gemini; do
  step $X/run_main.py --setting $S
done

# 2. Per-question scoring of the main runs, metadata routing (RMR), BM25 and hybrid baselines,
#    HTSR filing-cap selection on the validation set.
step $X/eval_stage1.py rescore --setting sllm_local  --run "$(run_id sllm_local)" --all-combos
step $X/eval_stage1.py rescore --setting llm_local   --run "$(run_id llm_local)"
step $X/eval_stage1.py rescore --setting sllm_gemini --run "$(run_id sllm_gemini)"
step $X/eval_stage1.py rescore --setting llm_gemini  --run "$(run_id llm_gemini)"
for S in sllm_local sllm_gemini llm_local llm_gemini; do
  step $X/eval_stage1.py rmr --setting $S
done
step $X/eval_stage1.py bm25     --setting sllm_local
step $X/eval_stage1.py valsweep --setting sllm_local
step $X/eval_stage1.py htsrcap  --setting sllm_local --cap 20
step $X/eval_stage1.py lar      --setting sllm_gemini

# 3. Additional runs: LAR re-run, FDR latency baseline, HTSR parameter sensitivity.
step $X/extra_eval.py lar   --setting sllm_local
step $X/extra_eval.py lar   --setting sllm_gemini
step $X/extra_eval.py fdr   --setting sllm_local
step $X/extra_eval.py sweep --setting sllm_local --per-level 100

# 4. Matched-routing comparison and the validated HTSR configuration
#    (filing cap 20, stage-1 reranking off; selected on the validation set).
step $X/eval_stage2.py matched --setting sllm_local
step $X/eval_stage2.py htsr --setting sllm_local --cap 20 --s1 off --val
step $X/eval_stage2.py htsr --setting sllm_local --cap 60 --s1 off --val
step $X/eval_stage2.py htsr --setting sllm_local --cap 20 --s1 off

# 5. Separate raw-filing-grounded question set (120 questions).
step $X/build_indep.py
step $X/indep_repr.py
step $X/eval_stage2.py indep --setting sllm_local --cap 20 --s1 off

# 6. Evidence scoring (SEH / EC) of every run.
step $X/rescore.py --settings sllm_local
step $X/rescore.py --settings sllm_local --files v5_matched v5_htsr_cap20_s1off_val v5_htsr_cap60_s1off_val v5_htsr_cap20_s1off_bench v5_indep

# 7. End-to-end QA (generation + two LLM judges), chunk-size study, latency.
step $X/e2e_generate.py
step $X/e2e_judge.py --htsr-file v5_htsr_cap20_s1off_bench --htsr-method "HTSR cap20 s1off"
step $X/chunk_eval.py --cap 20 --s1 off
step $X/latency.py --cap 20 --s1 off

# 8. Parsing validation and audit of evidence objects.
step $X/parse_validate_xbrl.py
step $X/parse_validate.py
step $X/free_audit.py

# 9. Tables (LaTeX, written to paper/), supplementary tables and figures.
step $A/make_tables.py
step $A/esm_tables.py
step paper/figures/fig_pipeline.py
step paper/figures/fig_results.py

echo "=== $(date '+%F %T') ALL_DONE" | tee -a "$LOG"
