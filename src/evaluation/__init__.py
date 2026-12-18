"""
Evaluation package: QA loading, metrics, run_evaluation runner.
"""
from .qa import load_pass_v2_sampled
from .metrics import eval_metrics_for_slice, eval_metrics_expanded, build_expansion_index, qid_of
from .runner import run_evaluation

__all__ = ["load_pass_v2_sampled", "eval_metrics_for_slice", "eval_metrics_expanded", "build_expansion_index", "qid_of", "run_evaluation"]
