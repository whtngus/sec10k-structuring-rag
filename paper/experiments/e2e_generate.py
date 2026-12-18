"""End-to-end QA, first pass: answers are generated from the context each retrieval method returned, and an LLM judges them.

100 questions (first 25 per level of the sLLM benchmark), methods FDR/CFT, HTSR, LAR, RMR, Oracle/SDC (top-10 chunks; the
same chunks used to compute SEH and DR).
Generator: gemini-2.5-flash (temperature 0, same prompt for every method). Judge: gemini-2.5-flash (temperature 0), compared against answer_gt.
Results: results/paper/sllm_local/v4_e2e.parquet
  python paper/experiments/e2e_generate.py [--n-per-level 25]
The API key comes from src/config.py (never printed).
"""
import argparse, glob, json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import CACHE_DIR, PAPER_RESULTS  # noqa: E402

SRC_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_ROOT))
EXT = PAPER_RESULTS / "sllm_local"
from evidence import corpus_path  # noqa: E402
CACHE = str(CACHE_DIR)
GEN_MODEL = JUDGE_MODEL = "gemini-2.5-flash"
METHODS = {"FDR/CFT": "cleaned_full", "HTSR": "contents_all", "LAR": "contents_all", "RMR": "contents_all", "Oracle/SDC": "contents_all"}

GEN_PROMPT = """You are a financial analyst. Answer the question using only the context below, which consists of excerpts from SEC 10-K filings.
Give a short answer (one to three sentences) that states the requested facts and figures exactly as they appear in the context.
If the context does not contain the information needed, answer exactly: INSUFFICIENT CONTEXT.

Question: {q}

Context:
{ctx}

Answer:"""

JUDGE_PROMPT = """You grade answers to financial questions about SEC 10-K filings.
Question: {q}
Reference answer: {ref}
Candidate answer: {ans}

Is the candidate answer correct? It is correct if it states the same facts and figures as the reference answer for what the question asks (equivalent units and rounding are acceptable); it is incorrect if a requested fact or figure is missing, different, or attributed to the wrong company or year, or if it says the context is insufficient.
Reply with one word: CORRECT or INCORRECT."""


def client():
    import os
    import src.config_sllm_local  # noqa: F401  (sets GEMINI_API_KEY in os.environ)
    from google import genai
    return genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def call(cl, model, prompt, max_tokens):
    from google.genai import types
    cfg = types.GenerateContentConfig(temperature=0.0, max_output_tokens=max_tokens,
                                      thinking_config=types.ThinkingConfig(thinking_budget=0))
    for attempt in range(6):
        try:
            t0 = time.time()
            r = cl.models.generate_content(model=model, contents=prompt, config=cfg)
            u = getattr(r, "usage_metadata", None)
            return (r.text or "").strip(), time.time() - t0, getattr(u, "prompt_token_count", None)
        except Exception as e:
            if attempt == 5:
                return f"__ERROR__ {e}", 0.0, None
            time.sleep(min(60, 5 * 2 ** attempt))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-per-level", type=int, default=25); a = ap.parse_args()
    import pandas as pd
    from tqdm.auto import tqdm
    import src.config_sllm_local as cfg
    from src.evaluation.qa import load_pass_v2_sampled
    qa, _ = load_pass_v2_sampled(cfg.QA_DIR, cfg.SAMPLE_PER_LEVEL)
    pick, cnt = [], {}
    for q in qa:
        if cnt.get(q["level"], 0) < a.n_per_level:
            pick.append(q); cnt[q["level"]] = cnt.get(q["level"], 0) + 1
    qids = {q["qid"] for q in pick}
    d = pd.concat([pd.read_parquet(EXT / "v4_rescore_bbffbb07ff1831d8.parquet"), pd.read_parquet(EXT / "v4_rmr.parquet")])
    d = d[(d.K == 10) & d.qid.isin(qids) & d.method.isin(list(METHODS))]
    done = pd.read_parquet(EXT / "v4_e2e.parquet") if (EXT / "v4_e2e.parquet").exists() else None
    if done is not None:  # skip (method, qid) pairs already scored
        d = d[~(d.method + "|" + d.qid).isin(set(done.method + "|" + done.qid))]
    need = {c for ids in d.top_chunk_ids for c in ids}
    text = {}
    for name in ["cleaned_full", "contents_all"]:
        for line in open(corpus_path(name, CACHE)):
            r = json.loads(line)
            if r.get("chunk_id") in need:
                text[r["chunk_id"]] = r.get("text", "")
    cl = client()
    rows = done.to_dict("records") if done is not None else []
    qmap = {q["qid"]: q for q in pick}
    for _, r in tqdm(d.iterrows(), total=len(d), desc="e2e"):
        q = qmap[r.qid]
        ctx = "\n\n---\n\n".join(text.get(c, "") for c in r.top_chunk_ids)
        ans, sec, ntok = call(cl, GEN_MODEL, GEN_PROMPT.format(q=q["query"], ctx=ctx), 400)
        ver, _, _ = call(cl, JUDGE_MODEL, JUDGE_PROMPT.format(q=q["query"], ref=q["answer_gt"], ans=ans), 5)
        nums = set(re.findall(r"\d[\d,]*\.?\d*", " ".join(q.get("must_include") or [])))
        nums = {n.rstrip(".,") for n in nums if len(n.rstrip(".,")) >= 2 and not re.fullmatch(r"(19|20)\d\d", n.rstrip(".,"))}
        rows.append({"method": r.method, "qid": r.qid, "level": int(q["level"]), "answer": ans, "verdict": ver,
                     "correct": float(ver.upper().startswith("CORRECT")), "insufficient": float("INSUFFICIENT" in ans.upper()),
                     "num_ok": float(all(n in ans for n in nums)) if nums else float("nan"), "n_nums": len(nums),
                     "input_tokens": ntok, "context_chars": len(ctx), "gen_sec": sec, "SEH": r.SEH_sa, "DR": r.DR})
        pd.DataFrame(rows).to_parquet(EXT / "v4_e2e.partial.parquet")
    df = pd.DataFrame(rows)
    df.to_parquet(EXT / "v4_e2e.parquet")
    print(df.groupby("method")[["correct", "num_ok", "insufficient", "SEH", "DR", "input_tokens", "gen_sec"]].mean().round(3))


if __name__ == "__main__":
    main()
