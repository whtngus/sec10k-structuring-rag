"""IO, hashing, text helpers."""
import hashlib
import json
from pathlib import Path
from typing import Any, List


def sha1_str(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path | str) -> List[dict]:
    path = Path(path)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_np(path: Path):
    import numpy as np
    return np.load(path)


def write_np(path: Path, arr) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)


def normalize_l2(x) -> "np.ndarray":
    import numpy as np
    norm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norm


def sliding_chunks(text: str, limit: int, overlap: int) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]
    out = []
    i = 0
    n = len(text)
    while i < n:
        j = min(n, i + limit)
        chunk = text[i:j].strip()
        if chunk:
            out.append(chunk)
        if j >= n:
            break
        i = max(0, j - overlap)
    return out
