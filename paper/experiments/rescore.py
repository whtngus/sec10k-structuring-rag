"""Re-score every stored retrieval run with the evidence matcher (evidence.py) from the stored top-30 chunk ids.

Input : results/paper/<setting>/{v4_*,v5_*}.parquet (one row per method x question x K; the K=30 row holds the
        full ranked list, smaller K are prefixes)
Output: results/paper/<setting>/v5_scores.parquet — method, source file, split, qid, level, K, DR, SEH, EC
        (reported definitions), SEH_v4 / EC_v4 (source-aware substring matching), SEH_lex / EC_lex (lexical), sec,
        l4_mode, n_obj, n_obj_free and, for the delivered-context variant, SEH_del / EC_del (top-K chunk text without
        context expansion).
  python paper/experiments/rescore.py [--settings sllm_local ...]
"""
import argparse, glob, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import CACHE_DIR  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from extra_eval import OUT_ROOT, load_config  # noqa: E402
from evidence import M, normalize, evidence_objects, _scaled_values, corpus_path  # noqa: E402

CACHE = str(CACHE_DIR)
CTX = 5000
K_LIST = [1, 3, 5, 10, 30]
SKIP = {"v4_e2e", "v4_e2e.partial", "v4_bm25.partial", "v4_htsrcap.partial", "v4_valsweep.partial"}


def load_qas(setting):
    cfg = load_config(setting)
    from src.evaluation.qa import load_pass_v2_sampled
    from src.evaluation.metrics import qid_of
    bench, _ = load_pass_v2_sampled(cfg.QA_DIR, cfg.SAMPLE_PER_LEVEL)
    used = {qid_of(q) for q in bench}
    allq = [json.loads(l) for lv in [1, 2, 3, 4] for l in open(Path(cfg.QA_DIR) / f"level{lv}.pass.jsonl")]
    val = [q for q in allq if not q.get("skip") and qid_of(q) not in used]
    out = {qid_of(q): (q, "bench") for q in bench}
    out.update({qid_of(q): (q, "val") for q in val})
    ind = HERE.parent / "independent" / "independent_qa.jsonl"
    if ind.exists():
        out.update({q["qid"]: (q, "indep") for q in map(json.loads, open(ind))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=["sllm_local", "llm_local", "sllm_gemini", "llm_gemini"])
    ap.add_argument("--files", nargs="*", default=None, help="only these stems (default: all v4_*/v5_* runs)")
    a = ap.parse_args()
    import pandas as pd
    from tqdm.auto import tqdm
    load_config("sllm_local")
    from src.evaluation.metrics import build_expansion_index, _build_expanded_parts

    corp, eidx = {}, {}
    for name in ["cleaned_full", "contents_all"]:
        rows = [json.loads(l) for l in open(corpus_path(name, CACHE))]
        corp[name] = {r["chunk_id"]: r for r in rows}
        eidx[name] = build_expansion_index(rows)
        print("loaded", name, len(rows), flush=True)
    which = lambda cid: "contents_all" if "::cleaned::" not in cid else "cleaned_full"
    ncache = {}

    def ntext(cid, expand=True):
        key = (cid, expand)
        if key not in ncache:
            t = which(cid)
            r = corp[t].get(cid) or {}
            if expand:
                l, m, rr = _build_expanded_parts({"chunk_id": cid, "doc_id": r.get("doc_id"), "text": r.get("text", "")}, CTX, eidx[t])
                txt = "\n".join(p for p in [l[-CTX:], m, rr[:CTX]] if p)
            else:
                txt = r.get("text", "")
            nt = normalize(txt)
            ncache[key] = (nt, _scaled_values(nt))
        return ncache[key]

    for setting in a.settings:
        qas = load_qas(setting)
        objs = {qid: evidence_objects(q) for qid, (q, _) in qas.items()}
        d_out = OUT_ROOT / setting
        files = sorted(p for p in d_out.glob("v[45]_*.parquet")
                       if p.stem not in SKIP and not p.stem.startswith("v5_scores") and ".max" not in p.stem
                       and ".partial" not in p.stem)
        if a.files:
            files = [p for p in files if p.stem in a.files]
        else:
            files = [p for p in files if not p.stem.startswith("v5_")]
        out = []
        for p in files:
            df = pd.read_parquet(p)
            if "top_chunk_ids" not in df.columns:
                continue
            df30 = df[df.K == 30].drop_duplicates(["method", "qid"])
            keep = [c for c in ["SEH", "EC", "SEH_sa", "EC_sa", "sec", "l4_mode", "split"] if c in df.columns]
            base = df.set_index(["method", "qid", "K"])[keep]
            base = base[~base.index.duplicated()]
            for _, r in tqdm(df30.iterrows(), total=len(df30), desc=f"{setting}/{p.stem}", mininterval=20):
                if r.qid not in qas:
                    continue
                q, split = qas[r.qid]
                ob, gold = objs[r.qid]
                cids, dids = list(r.top_chunk_ids), list(r.top_doc_ids)
                # hit[j][i]: candidate j recovers evidence object i
                hit, hit_d = [], []
                for cid, did in zip(cids, dids):
                    row_e, row_d = [], []
                    nt, sv = ntext(cid, True)
                    nd, svd = ntext(cid, False)
                    for f, an in ob:
                        ok_src = (did == f) if f is not None else (did in gold)
                        row_e.append(ok_src and M.match_norm(an, nt, sv))
                        row_d.append(ok_src and M.match_norm(an, nd, svd))
                    hit.append(row_e); hit_d.append(row_d)
                for k in K_LIST:
                    got = [any(h[i] for h in hit[:k]) for i in range(len(ob))]
                    got_d = [any(h[i] for h in hit_d[:k]) for i in range(len(ob))]
                    n = max(1, len(ob))
                    top = {x for x in dids[:k] if x}
                    b = base.loc[(r.method, r.qid, k)] if (r.method, r.qid, k) in base.index else {}
                    out.append({"file": p.stem, "method": r.method, "split": split, "qid": r.qid, "level": int(q.get("level", -1)),
                                "K": k, "DR": float(bool(gold) and set(gold).issubset(top)),
                                "SEH": float(bool(ob) and all(got)), "EC": sum(got) / n,
                                "SEH_del": float(bool(ob) and all(got_d)), "EC_del": sum(got_d) / n,
                                "SEH_v4": b.get("SEH_sa", float("nan")) if len(b) else float("nan"),
                                "EC_v4": b.get("EC_sa", float("nan")) if len(b) else float("nan"),
                                "SEH_lex": b.get("SEH", float("nan")) if len(b) else float("nan"),
                                "EC_lex": b.get("EC", float("nan")) if len(b) else float("nan"),
                                "sec": b.get("sec", float("nan")) if len(b) else float("nan"),
                                "l4_mode": (q.get("notes") or "").replace("l4_mode=", "") if int(q.get("level", 0)) == 4 else "",
                                "n_obj": len(ob), "n_obj_free": sum(1 for f, _ in ob if f is None),
                                "doc_ids_top": dids[:k] if k == 10 else None})
            if len(ncache) > 400_000:
                ncache.clear()
        res = pd.DataFrame(out)
        res.to_parquet(d_out / ("v5_scores.parquet" if not a.files else f"v5_scores_{'+'.join(a.files)}.parquet"))
        m = res[res.K == 10].groupby(["split", "file", "method"])[["DR", "SEH", "SEH_v4", "SEH_lex", "EC", "SEH_del"]].mean() * 100
        print(m.round(1).to_string())


if __name__ == "__main__":
    main()
