"""Representation check for the independent set — is each evidence object (source filing, anchor taken from the raw
HTML) present in the CFT text and in the SDC text of its filing? An object absent from a corpus cannot be retrieved
from it (a representation failure, reported separately from retrieval failures).
Output: paper/independent/representation.json
  python paper/experiments/indep_repr.py
"""
import glob, json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import CACHE_DIR  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evidence import M, normalize, _scaled_values, corpus_path  # noqa: E402

CACHE = str(CACHE_DIR)
qs = [json.loads(l) for l in open(HERE.parent / "independent" / "independent_qa.jsonl")]
need = {e["accession_id"] for q in qs for e in q["evidence"]}
text = {"CFT": defaultdict(list), "SDC": defaultdict(list)}
for name, key in [("cleaned_full", "CFT"), ("contents_all", "SDC")]:
    for line in open(corpus_path(name, CACHE)):
        r = json.loads(line)
        if r.get("doc_id") in need:
            text[key][r["doc_id"]].append(r.get("text", ""))
norm = {k: {d: normalize("\n".join(v)) for d, v in t.items()} for k, t in text.items()}
out = {"n_objects": 0, "by_type": {}}
for q in qs:
    for e in q["evidence"]:
        t = out["by_type"].setdefault(q["type"], {"n": 0, "CFT": 0, "SDC": 0})
        t["n"] += 1; out["n_objects"] += 1
        for k in ["CFT", "SDC"]:
            nt = norm[k].get(e["accession_id"], "")
            t[k] += bool(M.match_norm(e["anchor"], nt, _scaled_values(nt)))
out["CFT"] = sum(v["CFT"] for v in out["by_type"].values()); out["SDC"] = sum(v["SDC"] for v in out["by_type"].values())
(HERE.parent / "independent" / "representation.json").write_text(json.dumps(out, indent=1))
print(out)
