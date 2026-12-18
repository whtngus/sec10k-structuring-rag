"""
Result package: run_id, save/load result folder (config + log + records).
"""
from .run_id import run_id_from_config, result_dir
from .save_load import (
    save_result,
    load_result,
    try_load_result,
    load_eval_checkpoint_manifest,
    save_eval_checkpoint_manifest,
    eval_checkpoint_manifest_path,
)

__all__ = [
    "run_id_from_config",
    "result_dir",
    "save_result",
    "load_result",
    "try_load_result",
    "load_eval_checkpoint_manifest",
    "save_eval_checkpoint_manifest",
    "eval_checkpoint_manifest_path",
]
