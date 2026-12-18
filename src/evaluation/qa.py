"""QA pass data loading (per-level)."""
from pathlib import Path
from typing import Optional

from ..utils import read_jsonl


def load_pass_v2_sampled(qa_dir: Path, sample_per_level: Optional[int]) -> tuple:
    per_level = {}
    all_rows = []
    for lv in [1, 2, 3, 4]:
        p = qa_dir / f"level{lv}.pass.jsonl"
        if not p.exists():
            per_level[lv] = 0
            continue
        rows = read_jsonl(p)
        rows = [r for r in rows if not r.get("skip", False)]
        if sample_per_level is not None:
            rows = rows[:sample_per_level]
        for r in rows:
            r["level"] = int(r.get("level", lv))
            r["_level_file"] = lv
        per_level[lv] = len(rows)
        all_rows.extend(rows)
    return all_rows, per_level
