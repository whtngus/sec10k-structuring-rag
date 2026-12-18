"""Chunk-size sensitivity (Experiment B) on the 431 held-out validation questions (Local embeddings, sllm QA).

Chunk sizes (characters / overlap): 1,000/150, 2,000/300 (default), 4,000/600 — for both CFT and SDC; the summary index
(Stage 1 of HTSR) is the default one. Methods: FDR/CFT, FDR/SDC, RMR/SDC (rule-based routing), HTSR (final configuration,
--cap/--s1). Same embedder (jina-embeddings-v2-base-en, max 2,048 tokens), same reranker (bge-reranker-base, input
truncated at 512 tokens: query + chunk), top-50 reranked. Scores: evidence matcher (evidence.py), with the 5,000-character context
window (SEH/EC) and on the delivered chunks only (SEH_del/EC_del); returned context size in characters and in reranker
(WordPiece) tokens for the top-10 chunks; share of chunks that exceed the reranker's 512-token window.
  python paper/experiments/chunk_eval.py --cap 20 --s1 off
Output: results/paper/sllm_local/v5_chunk.parquet (+ v5_chunk_stats.json)
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from extra_eval import OUT_ROOT, load_config  # noqa: E402

SIZES = [(1000, 150), (2000, 300), (4000, 600)]
K_LIST = [1, 3, 5, 10, 30]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=20)
    ap.add_argument("--s1", default="off", choices=["on", "off"])
    ap.add_argument("--max-q", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config("sllm_local")
    import numpy as np, pandas as pd, faiss, random
    from tqdm.auto import tqdm
    from src.corpus import build_or_load_corpus
    from src.embedding import build_or_load_embeddings, make_embedder
    from src.index import build_or_load_faiss_index_block, build_docid_to_indices
    from src.reranker import CrossEncoderReranker
    from src.evaluation.qa import load_pass_v2_sampled
    from src.evaluation.metrics import qid_of, build_expansion_index, _build_expanded_parts
    from src.method import retrieve_method2_hier, apply_rerank
    from evidence import M, normalize, evidence_objects, _scaled_values
    from eval_stage2 import Dictionary

    bench, _ = load_pass_v2_sampled(cfg.QA_DIR, cfg.SAMPLE_PER_LEVEL)
    used = {qid_of(q) for q in bench}
    allq = [json.loads(l) for lv in [1, 2, 3, 4] for l in open(Path(cfg.QA_DIR) / f"level{lv}.pass.jsonl")]
    it = [q for q in allq if not q.get("skip") and qid_of(q) not in used][: a.max_q]
    print("validation questions", len(it), flush=True)

    cfg.ensure_dirs()
    embedder = make_embedder(cfg.EMBED_MODEL_NAME_OR_PATH, device=cfg.DEVICE, use_amp=True)
    reranker = CrossEncoderReranker(cfg.RERANK_MODEL_NAME_OR_PATH)
    summ = build_or_load_corpus("summaries_kp")
    emb_s, _, _ = build_or_load_embeddings("summaries_kp", summ, embedder)
    idx_s = build_or_load_faiss_index_block("summaries_kp", emb_s, block_size=100_000)
    D = Dictionary(summ)
    qE = embedder.encode([q["query"] for q in it], batch_size=cfg.QUERY_EMBED_BATCH_SIZE, max_length=cfg.QUERY_MAX_LENGTH, show_pbar=True)
    qe = {qid_of(q): np.asarray(v, dtype=np.float32).reshape(-1) for q, v in zip(it, qE)}
    objs = {qid_of(q): evidence_objects(q) for q in it}
    reranker._ensure_loaded()
    tok = reranker.tok
    rows, stats = [], {}
    N = max(max(K_LIST), cfg.RERANK_TOPN)
    for size, ov in SIZES:
        cfg.CHUNK_CHAR_LIMIT, cfg.CHUNK_CHAR_OVERLAP = size, ov
        t0 = time.time()
        res = {}
        for name in ["cleaned_full", "contents_all"]:
            corp = build_or_load_corpus(name)
            emb, _, _ = build_or_load_embeddings(name, corp, embedder)
            emb = np.asarray(emb, dtype=np.float32)
            index = faiss.IndexFlatIP(emb.shape[1]); index.add(emb)
            res[name] = (corp, emb, index, build_docid_to_indices(name, corp), build_expansion_index(corp))
        rng = random.Random(0)
        smp = [r["text"] for r in rng.sample(res["contents_all"][0], 3000)]
        ntok = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in smp]
        stats[size] = {"n_chunks_cft": len(res["cleaned_full"][0]), "n_chunks_sdc": len(res["contents_all"][0]),
                       "build_sec": round(time.time() - t0), "mean_tokens": float(np.mean(ntok)),
                       "share_over_510_tokens": float(np.mean([n > 510 for n in ntok]))}
        print(size, stats[size], flush=True)
        resolve = lambda n: res[n][:4]

        def dense(q, name, subset=None):
            corp, emb, index, d2i, _ = res[name]
            qv = qe[qid_of(q)]
            if subset is None:
                sc, ix = index.search(qv.reshape(1, -1), N)
                pairs = [(int(i), float(s)) for i, s in zip(ix[0], sc[0]) if i >= 0]
            else:
                idx = np.asarray([i for d in subset for i in d2i.get(d, [])], dtype=np.int64)
                if not len(idx):
                    return dense(q, name)
                s = emb[idx] @ qv
                o = np.argsort(-s)[:N]
                pairs = [(int(idx[j]), float(s[j])) for j in o]
            cands = [{"doc_id": corp[i].get("doc_id"), "chunk_id": corp[i].get("chunk_id"), "text": corp[i].get("text"),
                      "meta": corp[i], "score_dense": s} for i, s in pairs]
            return apply_rerank(q["query"], cands, reranker)

        def score(q, name, cands, method, sec):
            ob, gold = objs[qid_of(q)]
            eidx = res[name][4]
            hit, hitd = [], []
            for c in cands[:30]:
                l, m_, r_ = _build_expanded_parts(c, 5000, eidx)
                nt = normalize("\n".join(p for p in [l[-5000:], m_, r_[:5000]] if p)); sv = _scaled_values(nt)
                nd = normalize(c.get("text", "")); svd = _scaled_values(nd)
                okf = lambda f: (c.get("doc_id") == f) if f is not None else (c.get("doc_id") in gold)
                hit.append([okf(f) and M.match_norm(an, nt, sv) for f, an in ob])
                hitd.append([okf(f) and M.match_norm(an, nd, svd) for f, an in ob])
            for k in K_LIST:
                got = [any(h[i] for h in hit[:k]) for i in range(len(ob))]
                gotd = [any(h[i] for h in hitd[:k]) for i in range(len(ob))]
                top = {c.get("doc_id") for c in cands[:k]}
                txt = [c.get("text", "") for c in cands[:k]]
                rows.append({"size": size, "overlap": ov, "method": method, "qid": qid_of(q), "level": int(q["level"]), "K": k,
                             "DR": float(bool(gold) and set(gold) <= top), "SEH": float(bool(ob) and all(got)),
                             "EC": sum(got) / max(1, len(ob)), "SEH_del": float(bool(ob) and all(gotd)),
                             "EC_del": sum(gotd) / max(1, len(ob)), "ctx_chars": sum(map(len, txt)),
                             "ctx_tokens": sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in txt) if k == 10 else None,
                             "sec": sec})

        for q in tqdm(it, desc=f"size {size}", mininterval=30):
            t0 = time.time(); c = dense(q, "cleaned_full"); score(q, "cleaned_full", c, "FDR/CFT", time.time() - t0)
            t0 = time.time(); c = dense(q, "contents_all"); score(q, "contents_all", c, "FDR/SDC", time.time() - t0)
            comps, years = D.rule_extract(q["query"])
            ch = D.select([(cc, y) for cc in comps for y in years] or [(cc, None) for cc in comps])
            t0 = time.time(); c = dense(q, "contents_all", ch if ch else None); score(q, "contents_all", c, "RMR/SDC", time.time() - t0)
            t0 = time.time()
            c = retrieve_method2_hier(
                q["query"], embedder=embedder, reranker=reranker, corpus_summ_kp=summ, index_summ_kp=idx_s,
                resolve_target_corpus=resolve, top_summ_chunks=100, use_rerank_stage1=a.s1 == "on",
                rerank_topn_stage1=cfg.M2_RR_TOPN_S1, top_docs=a.cap, target_corpus_name="contents_all", topk=30,
                use_rerank_stage2=True, rerank_topn_stage2=cfg.M2_RR_TOPN_S2, fallback_to_global=True,
                q_emb_vec=qe[qid_of(q)].reshape(1, -1), stage_info={})
            score(q, "contents_all", c, "HTSR", time.time() - t0)
        pd.DataFrame(rows).to_parquet(OUT_ROOT / "sllm_local" / "v5_chunk.partial.parquet")
        del res
    df = pd.DataFrame(rows)
    df.to_parquet(OUT_ROOT / "sllm_local" / "v5_chunk.parquet")
    (OUT_ROOT / "sllm_local" / "v5_chunk_stats.json").write_text(json.dumps({"args": vars(a), "stats": stats}, indent=1))
    print((df[df.K == 10].groupby(["size", "method"])[["DR", "SEH", "SEH_del", "EC", "ctx_tokens"]].mean()).round(3))


if __name__ == "__main__":
    main()
