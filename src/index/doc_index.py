"""doc_id -> indices, doc_id -> item_id -> indices caches."""
import json
from typing import Dict, List

from .. import config
from ..utils import read_json, sha1_str, write_json


def build_docid_to_indices(corpus_name: str, corpus_rows: List[dict]) -> Dict[str, List[int]]:
    cfg = {"corpus": corpus_name, "n_rows": len(corpus_rows)}
    key = sha1_str(json.dumps(cfg, sort_keys=True))
    path = config.CACHE_DIR / f"docid2idx_{corpus_name}_{key}.json"
    if path.exists():
        obj = read_json(path)
        return {k: [int(x) for x in v] for k, v in obj.items()}
    mp: Dict[str, List[int]] = {}
    for i, r in enumerate(corpus_rows):
        d = r.get("doc_id")
        if d:
            mp.setdefault(d, []).append(i)
    write_json(path, mp)
    print(f"[cache] saved docid2idx for {corpus_name}: docs={len(mp)}")
    return mp


def build_docitem_to_indices(corpus_name: str, corpus_rows: List[dict]) -> Dict[str, Dict[str, List[int]]]:
    cfg = {"corpus": corpus_name, "n_rows": len(corpus_rows), "kind": "docitem2idx_v2"}
    key = sha1_str(json.dumps(cfg, sort_keys=True))
    path = config.CACHE_DIR / f"docitem2idx_{corpus_name}_{key}.json"
    if path.exists():
        try:
            obj = read_json(path)
            if all(isinstance(v, dict) for v in obj.values()):
                return {
                    doc_id: {item_id: [int(x) for x in idxs] for item_id, idxs in (mp or {}).items()}
                    for doc_id, mp in obj.items()
                }
        except Exception:
            pass
        print(f"[cache invalid] rebuilding docitem2idx for {corpus_name}")
    out: Dict[str, Dict[str, List[int]]] = {}
    for i, r in enumerate(corpus_rows):
        d = r.get("doc_id")
        if not d:
            continue
        it = str(r.get("item_id")) if r.get("item_id") is not None else "__NONE__"
        out.setdefault(d, {}).setdefault(it, []).append(i)
    write_json(path, out)
    print(f"[cache] saved docitem2idx for {corpus_name}: docs={len(out)}")
    return out
