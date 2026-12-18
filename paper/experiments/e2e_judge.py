"""End-to-end QA (Experiment C): adds the hybrid baseline and the final HTSR configuration to the first-pass answers
(e2e_generate.py), re-judges every answer with a second judge, computes delivered-context evidence hits, and writes a
blinded sheet for human verification.

Same 100 questions (first 25 per level), same generator (gemini-2.5-flash, temperature 0, thinking off), same prompt,
same context budget (the top-10 chunks the method returned, without context expansion) for every method.
Methods: FDR/CFT, Hybrid/CFT, HTSR (final configuration), LAR, RMR, Oracle/SDC. Answers in v4_e2e.parquet are reused
for the methods whose top-10 lists are unchanged (FDR/CFT, LAR, RMR, Oracle/SDC); HTSR-final and Hybrid/CFT are generated.
Judges: J1 gemini-2.5-flash (same model as the generator); J2 gemini-3.1-pro-preview (a different model).
Delivered SEH: evidence matcher on exactly the delivered chunks (rescore.py, column SEH_del).
Human sheet: 40 questions (10 per level) x all methods, rows shuffled, method names hidden (key in a separate file).
  python paper/experiments/e2e_judge.py --htsr-file v5_htsr_cap20_s1off_bench --htsr-method "HTSR cap20 s1off"
Output: results/paper/sllm_local/v5_e2e.parquet, paper/independent/e2e_human_sheet.csv (+ _key.csv)
"""
import argparse, csv, glob, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import CACHE_DIR, PAPER_RESULTS  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from e2e_generate import GEN_PROMPT, JUDGE_PROMPT, GEN_MODEL, call, client  # noqa: E402

EXT = PAPER_RESULTS / "sllm_local"
from evidence import corpus_path  # noqa: E402
CACHE = str(CACHE_DIR)
J2 = "gemini-3.1-pro-preview"


def judge2(cl, prompt):
    from google.genai import types
    cfg = types.GenerateContentConfig(temperature=0.0, max_output_tokens=2000)
    import time
    for attempt in range(6):
        try:
            r = cl.models.generate_content(model=J2, contents=prompt, config=cfg)
            return (r.text or "").strip()
        except Exception as e:  # noqa: BLE001
            if attempt == 5:
                return f"__ERROR__ {e}"
            time.sleep(min(60, 5 * 2 ** attempt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--htsr-file", required=True)
    ap.add_argument("--htsr-method", required=True)
    a = ap.parse_args()
    import pandas as pd
    from tqdm.auto import tqdm
    sys.path.insert(0, str(HERE))
    from extra_eval import load_config
    load_config("sllm_local")
    import src.config_sllm_local as cfg
    from src.evaluation.qa import load_pass_v2_sampled
    qa, _ = load_pass_v2_sampled(cfg.QA_DIR, cfg.SAMPLE_PER_LEVEL)
    pick, cnt = [], {}
    for q in qa:
        if cnt.get(q["level"], 0) < 25:
            pick.append(q); cnt[q["level"]] = cnt.get(q["level"], 0) + 1
    qmap = {q["qid"]: q for q in pick}
    old = pd.read_parquet(EXT / "v4_e2e.parquet")
    old = old[old.method.isin(["FDR/CFT", "LAR", "RMR", "Oracle/SDC"])]
    new_src = {"Hybrid/CFT": ("v4_bm25", "Hybrid/CFT"), "HTSR": (a.htsr_file, a.htsr_method)}
    need = []
    for name, (f, m) in new_src.items():
        d = pd.read_parquet(EXT / f"{f}.parquet")
        d = d[(d.K == 10) & (d.method == m) & d.qid.isin(set(qmap))].drop_duplicates("qid")
        need += [(name, r.qid, list(r.top_chunk_ids)) for r in d.itertuples()]
    out_p = EXT / "v5_e2e.partial.parquet"
    rows = pd.read_parquet(out_p).to_dict("records") if out_p.exists() else []
    have = {(r["method"], r["qid"]) for r in rows}
    ids = {c for _, _, cs in need for c in cs}
    text = {}
    for name in ["cleaned_full", "contents_all"]:
        for line in open(corpus_path(name, CACHE)):
            r = json.loads(line)
            if r.get("chunk_id") in ids:
                text[r["chunk_id"]] = r.get("text", "")
    cl = client()
    for name, qid, cs in tqdm(need, desc="generate"):
        if (name, qid) in have:
            continue
        q = qmap[qid]
        ctx = "\n\n---\n\n".join(text.get(c, "") for c in cs)
        ans, sec, ntok = call(cl, GEN_MODEL, GEN_PROMPT.format(q=q["query"], ctx=ctx), 400)
        ver, _, _ = call(cl, GEN_MODEL, JUDGE_PROMPT.format(q=q["query"], ref=q["answer_gt"], ans=ans), 5)
        rows.append({"method": name, "qid": qid, "level": int(q["level"]), "answer": ans, "verdict": ver,
                     "correct": float(ver.upper().startswith("CORRECT")), "insufficient": float("INSUFFICIENT" in ans.upper()),
                     "input_tokens": ntok, "context_chars": len(ctx), "gen_sec": sec})
        pd.DataFrame(rows).to_parquet(out_p)
    keep = ["method", "qid", "level", "answer", "verdict", "correct", "insufficient", "input_tokens", "context_chars", "gen_sec"]
    df = pd.concat([old[keep], pd.DataFrame(rows)[keep]], ignore_index=True)
    # second judge
    j2p = EXT / "v5_e2e_j2.json"
    j2 = json.loads(j2p.read_text()) if j2p.exists() else {}
    for r in tqdm(df.itertuples(), total=len(df), desc="judge2"):
        k = f"{r.method}|{r.qid}"
        if k in j2:
            continue
        q = qmap[r.qid]
        j2[k] = judge2(cl, JUDGE_PROMPT.format(q=q["query"], ref=q["answer_gt"], ans=r.answer))
        if len(j2) % 20 == 0:
            j2p.write_text(json.dumps(j2))
    j2p.write_text(json.dumps(j2))
    df["verdict_j2"] = [j2[f"{m}|{q}"] for m, q in zip(df.method, df.qid)]
    df["correct_j2"] = df.verdict_j2.map(lambda v: float(bool(re.match(r"\W*CORRECT", str(v).upper()))))
    df = df.rename(columns={"correct": "correct_j1", "verdict": "verdict_j1"})
    df.to_parquet(EXT / "v5_e2e.parquet")
    # blinded human sheet: 10 questions per level, all methods
    rng = random.Random(0)
    lv = {}
    for q in pick:
        lv.setdefault(q["level"], []).append(q["qid"])
    hq = [x for l in sorted(lv) for x in sorted(rng.sample(lv[l], 10))]
    sub = df[df.qid.isin(hq)].sample(frac=1.0, random_state=0).reset_index(drop=True)
    sub["item_id"] = [f"H{i+1:03d}" for i in range(len(sub))]
    outd = HERE.parent / "independent"
    with open(outd / "e2e_human_sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "question", "reference_answer", "candidate_answer", "human_verdict(CORRECT/INCORRECT)", "comment"])
        for r in sub.itertuples():
            q = qmap[r.qid]
            w.writerow([r.item_id, q["query"], q["answer_gt"], r.answer, "", ""])
    sub[["item_id", "method", "qid", "level", "correct_j1", "correct_j2"]].to_csv(outd / "e2e_human_sheet_key.csv", index=False)
    print(df.groupby("method")[["correct_j1", "correct_j2", "insufficient", "input_tokens"]].mean().round(3))
    print("J1-J2 agreement", float((df.correct_j1 == df.correct_j2).mean()))


if __name__ == "__main__":
    main()
