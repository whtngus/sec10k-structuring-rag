"""Save/load result folder (config.json, run.log, run_meta.json, records)."""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from ..utils import read_json, write_json

from .run_id import _config_snapshot, run_id_from_config, result_dir


def save_result(
    records: pd.DataFrame,
    run_meta: Dict[str, Any],
    run_id: Optional[str] = None,
    run_description: Optional[str] = None,
    start_time: Optional[str] = None,
    errors_df: Optional[pd.DataFrame] = None,
) -> Path:
    dir_path = result_dir(run_id)
    dir_path.mkdir(parents=True, exist_ok=True)
    write_json(dir_path / "config.json", _config_snapshot())
    records.to_parquet(dir_path / "records.parquet", index=False)
    records.to_csv(dir_path / "records.csv", index=False)
    if errors_df is not None and not errors_df.empty:
        errors_df.to_parquet(dir_path / "records_errors.parquet", index=False)
        errors_df.to_csv(dir_path / "records_errors.csv", index=False)

    completed_at = datetime.now(timezone.utc).isoformat()
    meta_for_file = {
        **run_meta,
        "description": run_description or "",
        "started_at": start_time or "",
        "completed_at": completed_at,
    }
    write_json(dir_path / "run_meta.json", meta_for_file)

    log_lines = [
        "=== Run log ===",
        f"run_id: {run_id or run_id_from_config()}",
        "",
        "--- Run info (description, start/end time) ---",
        f"description: {run_description or '(none)'}",
        f"started_at: {start_time or '(not recorded)'}",
        f"completed_at: {completed_at}",
        "",
        "--- Parameters ---",
        json.dumps(_config_snapshot(), indent=2, ensure_ascii=False),
        "",
        "--- Run meta ---",
        json.dumps(run_meta, indent=2, ensure_ascii=False),
        "",
        "--- Result summary ---",
        f"Total rows: {len(records)}",
    ]
    if not records.empty and "corpus" in records.columns:
        log_lines.append("Corpus / rerank counts:")
        for (c, r), g in records.groupby(["corpus", "rerank"]):
            log_lines.append(f"  {c} | {r}: {len(g)}")
    if errors_df is not None and not errors_df.empty:
        log_lines.append(f"Error rows (K=ERROR_ANALYSIS_K, doc_hit_any==0 or must_include_strict_hit==0): {len(errors_df)}")
    log_lines.append("")
    log_path = dir_path / "run.log"
    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    print(f"[save] result dir: {dir_path}")
    return dir_path


def load_result(run_id: Optional[str] = None) -> Optional[tuple]:
    dir_path = result_dir(run_id)
    parquet_path = dir_path / "records.parquet"
    config_path = dir_path / "config.json"
    if not parquet_path.exists() or not config_path.exists():
        return None
    records = pd.read_parquet(parquet_path)
    cfg = read_json(config_path)
    run_meta_path = dir_path / "run_meta.json"
    run_meta = read_json(run_meta_path) if run_meta_path.exists() else {}
    return records, cfg, run_meta


def try_load_result(use_cache: bool = True, run_id: Optional[str] = None) -> Optional[tuple]:
    if not use_cache:
        return None
    return load_result(run_id)


def eval_checkpoint_manifest_path(run_id: Optional[str] = None) -> Path:
    return result_dir(run_id) / "eval_checkpoint.json"


def load_eval_checkpoint_manifest(run_id: Optional[str] = None) -> Optional[dict]:
    p = eval_checkpoint_manifest_path(run_id)
    if not p.exists():
        return None
    return read_json(p)


def save_eval_checkpoint_manifest(run_id: Optional[str], units_done: list, extra: Optional[Dict[str, Any]] = None) -> Path:
    rid = run_id or run_id_from_config()
    p = eval_checkpoint_manifest_path(rid)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "units_done": list(units_done),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "run_id": rid,
    }
    if extra:
        data.update(extra)
    write_json(p, data)
    print(f"[checkpoint] manifest saved: {len(units_done)} units -> {p.name}")
    return p
