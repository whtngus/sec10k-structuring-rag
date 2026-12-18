#!/usr/bin/env python3
"""
Entry point for the retrieval evaluation (FDR, HTSR, LAR and context expansion).

Run from the repository root:
    python main.py [options]

Results are written to results/<run_id>/ and reloaded from there when the
configuration is unchanged. A free-text run note can be attached with
``--description "..."`` (or ``run_evaluation(..., run_description="...")``).
"""
import argparse
import json
import sys
from pathlib import Path

# Put the repository root on sys.path so that `src` is importable
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.evaluation import run_evaluation
from src.result import run_id_from_config, result_dir, eval_checkpoint_manifest_path


_LIST_COLUMNS_FOR_CSV = (
    "top_k_doc_ids",
    "top_k_chunk_ids",
    "must_include_hits",
    "s1_doc_candidates",
    "m2_doc_ids",
    "xbrl_doc_ids",
    "llm_selected",
    "llm_candidates",
)


def _save_records_with_csv(df, pq_path, csv_path) -> None:
    """Save records.parquet as is, and records.csv with list/np.ndarray columns
    serialized as JSON strings (pandas to_csv would write repr(), which is hard
    to parse back)."""
    import json
    import numpy as np
    df.to_parquet(pq_path, index=False)
    if not csv_path.exists():
        return

    def _to_jsonable(x):
        if x is None:
            return ""
        if isinstance(x, np.ndarray):
            x = x.tolist()
        if isinstance(x, (list, tuple)):
            return json.dumps(list(x), ensure_ascii=False)
        return x

    df_csv = df.copy()
    for col in _LIST_COLUMNS_FOR_CSV:
        if col in df_csv.columns:
            df_csv[col] = df_csv[col].map(_to_jsonable)
    df_csv.to_csv(csv_path, index=False)


def _drop_m4_from_records(rid: str) -> int:
    """Remove all rows whose corpus is method4[*] from records.parquet (and records.csv).
    Returns the number of rows removed."""
    import pandas as pd
    rdir = result_dir(rid)
    pq = rdir / "records.parquet"
    if not pq.exists():
        return 0
    df = pd.read_parquet(pq)
    if df.empty or "corpus" not in df.columns:
        return 0
    mask = df["corpus"].astype(str).str.startswith("method4[")
    n = int(mask.sum())
    if n == 0:
        return 0
    df2 = df.loc[~mask].reset_index(drop=True)
    _save_records_with_csv(df2, pq, rdir / "records.csv")
    return n


def _drop_expansion_from_records(rid: str) -> int:
    """Remove all rows with ctx_expansion > 0 from records.parquet (and records.csv).
    Returns the number of rows removed."""
    import pandas as pd
    rdir = result_dir(rid)
    pq = rdir / "records.parquet"
    if not pq.exists():
        return 0
    df = pd.read_parquet(pq)
    if df.empty or "ctx_expansion" not in df.columns:
        return 0
    mask = pd.to_numeric(df["ctx_expansion"], errors="coerce").fillna(0).astype(int) > 0
    n = int(mask.sum())
    if n == 0:
        return 0
    df2 = df.loc[~mask].reset_index(drop=True)
    _save_records_with_csv(df2, pq, rdir / "records.csv")
    return n


def _drop_expansion_from_checkpoint(rid: str) -> int:
    """Remove the 'expansion' unit from units_done in eval_checkpoint.json,
    keeping the M1-M5 units. Returns the number of units removed (0 or 1)."""
    cp = eval_checkpoint_manifest_path(rid)
    if not cp.exists():
        return 0
    try:
        data = json.loads(cp.read_text(encoding="utf-8"))
    except Exception:
        return 0
    units = data.get("units_done") or []
    kept = [u for u in units if str(u) != "expansion"]
    removed = len(units) - len(kept)
    if removed == 0:
        return 0
    data["units_done"] = kept
    cp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return removed


def _drop_m4_from_checkpoint(rid: str) -> int:
    """Remove the m4:: and expansion units from units_done in eval_checkpoint.json.
    (Context expansion builds on the M4 results, so it must be recomputed together with M4.)
    Returns the number of units removed."""
    cp = eval_checkpoint_manifest_path(rid)
    if not cp.exists():
        return 0
    try:
        data = json.loads(cp.read_text(encoding="utf-8"))
    except Exception:
        return 0
    units = data.get("units_done") or []
    kept = [u for u in units if not (str(u).startswith("m4::") or str(u) == "expansion")]
    removed = len(units) - len(kept)
    if removed == 0:
        return 0
    data["units_done"] = kept
    cp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return removed


def main():
    parser = argparse.ArgumentParser(
        description="Retrieval evaluation (methods 1-4); saves results/logs and reloads the cache for an unchanged configuration"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="ignore the cache, recompute everything and save",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="run_id used for saving/loading (default: hash of the configuration)",
    )
    parser.add_argument(
        "--description",
        type=str,
        default="",
        help="free-text note for this run",
    )
    parser.add_argument(
        "--clear-checkpoint",
        action="store_true",
        help="delete only results/<run_id>/eval_checkpoint.json (use --no-cache for a full reset)",
    )
    parser.add_argument(
        "--redo-m4",
        action="store_true",
        help=(
            "remove only the method4 results from results/<run_id>/ and recompute M4, "
            "reusing M1/M2/M3/M5. "
            "Use after changing config.M4_LLM_MODEL (e.g. gemini-2.5-flash)."
        ),
    )
    parser.add_argument(
        "--redo-expansion",
        action="store_true",
        help=(
            "remove only the ctx_expansion>0 rows from results/<run_id>/ and recompute the "
            "context-expansion evaluation (M1-M5 retrieval results are reused). "
            "Use after changing the must_include matching policy (e.g. per-candidate -> join) "
            "or adding CONTEXT_EXPANSION_SIZES."
        ),
    )
    args = parser.parse_args()
    use_cache = not args.no_cache
    run_id = args.run_id
    rid = run_id or run_id_from_config()
    if args.clear_checkpoint:
        cp = eval_checkpoint_manifest_path(rid)
        if cp.exists():
            cp.unlink()
            print(f"[checkpoint] deleted: {cp}")

    if args.redo_m4:
        n_rows = _drop_m4_from_records(rid)
        n_units = _drop_m4_from_checkpoint(rid)
        # _drop_m4_from_checkpoint also removes the 'expansion' unit, so the stored
        # ctx_expansion>0 rows (including M1/M2/M5 expansions) are removed as well to keep
        # records and checkpoint consistent and avoid duplicate rows on recomputation.
        n_exp_rows = _drop_expansion_from_records(rid)
        print(
            f"[redo-m4] run_id={rid} | removed {n_rows} method4 rows + "
            f"{n_exp_rows} ctx_expansion>0 rows from records.parquet, "
            f"{n_units} m4::/expansion units from eval_checkpoint.json -> M4 and expansion will be recomputed"
        )
    
    # The context-expansion stage is always recomputed.
    args.redo_expansion = True

    if args.redo_expansion:
        n_rows = _drop_expansion_from_records(rid)
        n_units = _drop_expansion_from_checkpoint(rid)
        print(
            f"[redo-expansion] run_id={rid} | removed {n_rows} ctx_expansion>0 rows from records.parquet, "
            f"{n_units} 'expansion' units from eval_checkpoint.json -> ctx_expansion will be recomputed"
        )
    
    print("run_id:", rid)
    print("result_dir:", result_dir(rid))
    print("use_cache:", use_cache)
    if args.description:
        print("description:", args.description[:80] + ("..." if len(args.description) > 80 else ""))

    df = run_evaluation(
        use_cache=use_cache,
        run_id=run_id,
        run_description=args.description.strip() or None,
        use_query_emb_cache=use_cache,
    )
    print("Records:", len(df))
    if not df.empty:
        _want = (
            "doc_hit_any",
            "doc_hit_strict",
            "must_include_strict_hit",
            "must_include_hit_ratio",
        )
        _show = [c for c in _want if c in df.columns]
        if _show:
            _m = df[_show].mean(numeric_only=True)
            print("[metrics mean, all rows]", _m.to_dict())
        _miss = [c for c in _want if c not in df.columns]
        if _miss:
            print(
                "[metrics] columns missing from the DataFrame, not averaged:",
                _miss,
                "(running `python main.py` once more backfills and saves doc_hit_strict)",
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
