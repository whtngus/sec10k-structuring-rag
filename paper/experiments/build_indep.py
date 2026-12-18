"""Independent evaluation set (Experiment B) grounded in the raw SEC filings (origin.htm), not in CFT or SDC.

Four types x 30 questions (generated from more candidates, then filtered):
  T1 narrative     a passage of the raw filing text; names company and fiscal year
  T2 table         a raw HTML <table> (rendered by an independent lxml parser); asks for reported figures
  T3 indirect      names neither the company nor its ticker: the company is identified by products, segments,
                   subsidiaries or other distinctive facts from Item 1; the fiscal year is explicit
  T4 relative/multi two filings (same company, consecutive fiscal years; or two companies, same year); the period is
                   given relatively or by fiscal-year-end month (e.g. 'the fiscal year ending in January 2024')
Generator: gemini-2.5-flash (temperature 0). Independent checker: gemini-3.1-pro-preview (answerability, unambiguous
identification of company and period, anchors sufficient). Automatic checks: every evidence quote occurs verbatim
(normalized) in the raw filing text; every anchor occurs in its quote (evidence.py matcher); T3 questions contain no company
name, alias or ticker of any corpus company (rule extractor finds none); T4 needs two filings with anchors from each.
No retrieval method was run on these questions before the HTSR configuration was frozen (Section 5.7).
Expert review: NOT performed by this script; independent_review_sheet.csv is the sheet for it.

Outputs (paper/independent/):
  independent_qa.jsonl       accepted questions in the benchmark schema (+ type, evidence objects with source quotes)
  independent_candidates.jsonl  every candidate with its check results
  independent_review_sheet.csv  for expert verification (question, answer, quotes, accession, SEC URL)
  python paper/experiments/build_indep.py [--per-type 30] [--cand-per-type 55]
"""
import argparse, csv, json, os, random, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import FILINGS_DIR  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from evidence import match, normalize  # noqa: E402

DATA = FILINGS_DIR
OUT = HERE.parent / "independent"
GEN, CHK = "gemini-2.5-flash", "gemini-3.1-pro-preview"


# ------------------------------------------------------------------ raw filing → text (independent of the pipeline)
def raw_text_and_tables(path):
    from lxml import html as LH
    doc = LH.parse(str(path)).getroot()
    for bad in doc.xpath("//script|//style|//*[local-name()='header']"):
        bad.getparent().remove(bad)
    tables = []
    for t in doc.xpath("//table"):
        grid = []
        for tr in t.xpath(".//tr"):
            cells = [re.sub(r"\s+", " ", "".join(td.itertext())).strip() for td in tr.xpath("./td|./th")]
            cells = [c for c in cells if c and c != "$"]
            merged = []
            for c in cells:  # re-attach the ')' and '%' that SEC tables put in their own cells
                if merged and c in (")", "%", ")%"):
                    merged[-1] += c
                else:
                    merged.append(c)
            cells = merged
            if cells:
                grid.append(cells)
        flat = " ".join(" ".join(r) for r in grid).lower()
        fin = sum(w in flat for w in ("total", "revenue", "net ", "income", "cash", "expense", "assets", "sales", "operating"))
        if (len(grid) >= 4 and sum(bool(re.search(r"\d{2}", " ".join(r))) for r in grid) >= 3 and fin >= 2
                and "exhibit" not in flat[:400] and "incorporated by reference" not in flat):
            tables.append(grid)
    for el in doc.iter("p", "div", "tr", "li", "br", "h1", "h2", "h3", "h4", "table"):
        el.tail = "\n" + (el.tail or "")
    for el in doc.iter("td", "th"):
        el.tail = " | " + (el.tail or "")
    text = "\n".join(re.sub(r"[ \t\xa0]+", " ", s).strip() for s in doc.text_content().split("\n"))
    text = re.sub(r"\n{2,}", "\n", text)
    return text, tables


def section(text, item):
    """rough Item window: last heading occurrence that is followed by substantial text (skip the table of contents)."""
    pat = {"1": r"item\s*1\.?\s*business", "7": r"item\s*7\.?\s*management", "1a": r"item\s*1a\.?\s*risk"}[item]
    ms = [m.start() for m in re.finditer(pat, text, flags=re.I)]
    for s in reversed(ms):
        if len(text) - s > 20000:
            return text[s: s + 60000]
    return text[ms[-1]: ms[-1] + 60000] if ms else text[: 60000]


def table_text(grid, max_rows=40):
    return "\n".join(" | ".join(r) for r in grid[:max_rows])


# ------------------------------------------------------------------ LLM
def client():
    import src.config_sllm_local  # noqa: F401  (sets the API key in the environment; never printed)
    from google import genai
    return genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def call(cl, model, prompt, max_tokens=1500, json_mode=True):
    from google.genai import types
    kw = dict(temperature=0.0, max_output_tokens=max_tokens)
    if json_mode:
        kw["response_mime_type"] = "application/json"
    if "2.5-flash" in model:
        kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    cfg = types.GenerateContentConfig(**kw)
    for attempt in range(6):
        try:
            r = cl.models.generate_content(model=model, contents=prompt, config=cfg)
            return (r.text or "").strip()
        except Exception as e:  # noqa: BLE001
            if attempt == 5:
                return f"__ERROR__ {str(e)[:200]}"
            time.sleep(min(60, 5 * 2 ** attempt))


COMMON = """Write ONE question about an SEC 10-K filing, its reference answer, and its evidence.
Rules:
- When the question names a company, use its common name as an analyst would write it (e.g. "Synopsys", "Adobe"), not the all-caps legal name.
- The question must be answerable from the excerpt(s) alone, have one correct answer, and must not be answerable for another company or year with the same evidence.
- "quotes": verbatim sentences or table rows copied exactly from the excerpt that contain the answer (1-3 per filing).
- "anchors": 1-4 short strings copied exactly from the quotes that any correct answer must rest on (prefer exact figures with their units, dates, or distinctive names; do not use generic words).
- Output JSON only: {"question": str, "answer": str, "evidence": [{"filing": "A" or "B", "quote": str, "anchors": [str, ...]}]}
"""

T_PROMPTS = {
    "T1": "Type: narrative fact. The question must name the company ({company}) and the fiscal year ({fy}) and ask about a specific fact stated in the narrative text (not a table).\n",
    "T2": ("Type: table figure. The question must name the company ({company}) and ask for one or two figures that the table reports for the filing's own fiscal year {fy} (the period ended {end_full}); never ask about a comparative prior-year column. "
           "The quotes must include the table's column-header row (with the year or date), the line that states the unit (e.g. 'in millions') if the table has one, and the row(s) with the figures; the anchors are the figures exactly as printed.\n"),
    "T3": ("Type: indirect identification. The question must NOT contain the company name ({company}), any word of it, its ticker, or any brand or product name that contains the company name. "
           "Instead, the question itself must describe the company by two or three distinctive facts from the business description excerpt (for example its main products, segments, a named subsidiary, headquarters city, founding year) "
           "so that a financial analyst can tell that only this company fits. State the fiscal year explicitly ({fy}). Ask about one specific, definitively stated fact or figure (with its unit) from Excerpt A, and quote the sentence that states it.\n"
           "Example form: 'For fiscal {fy}, what ... did the Santa Clara-based maker of GPUs and the CUDA platform report?'\n"),
    "T4": ("Type: two filings, relative period. Filing A is {company} fiscal {fy}; filing B is {company2} fiscal {fy2}. Both excerpts are financial-statement tables. "
           "Ask for the same line item (or two comparable line items) from each filing, for each filing's own fiscal year column only, naming each company by its common name. "
           "Do not write the fiscal years as plain years; refer to the periods by fiscal-year end month and year (for example 'the fiscal year that ended in {end_a}') or relatively ('the year before'). "
           "For each filing, quote the column-header row, the unit line if present (e.g. 'In millions'), and the row with the figure; the anchors are the figures exactly as printed, at least one per filing.\n"),
}

CHECK = """You audit a question written for a retrieval benchmark over SEC 10-K filings.
Question: {q}
Reference answer: {a}
Evidence (quotes from the filings):
{ev}
Intended filings: {targets}

Answer each with true or false:
1. "identifies": a financial analyst can tell, from the question alone, exactly which company (or companies) and which fiscal period(s) it refers to, and these are the intended filings.
2. "answerable": the quotes alone support the reference answer completely.
3. "anchors_ok": the anchors listed are present in the quotes and are needed for a correct answer.
4. "unambiguous": the question has a single correct answer.
Output JSON only: {{"identifies": bool, "answerable": bool, "anchors_ok": bool, "unambiguous": bool, "reason": str}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=30)
    ap.add_argument("--cand-per-type", type=int, default=55)
    ap.add_argument("--types", nargs="+", default=["T1", "T2", "T3", "T4"])
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    import pandas as pd
    sys.path.insert(0, str(HERE))
    from extra_eval import load_config
    load_config("sllm_local")
    import src.config_sllm_local as cfg
    from src.evaluation.qa import load_pass_v2_sampled
    from src.evaluation.runner import build_or_load_corpus
    from eval_stage2 import Dictionary, core

    OUT.mkdir(exist_ok=True)
    lst = pd.read_csv(HERE.parent / "ESM_2.csv", dtype=str).rename(columns={"period_end_calendar_year": "fiscal_year"})
    lst = lst[lst.accession_number.map(lambda x: (DATA / x / "origin.htm").exists())]
    D = Dictionary(build_or_load_corpus("summaries_kp"))
    bench, _ = load_pass_v2_sampled(cfg.QA_DIR, cfg.SAMPLE_PER_LEVEL)
    bench_q = {normalize(q["query"]) for q in bench}
    rng = random.Random(a.seed)
    cl = client()
    cand_p = OUT / "independent_candidates.jsonl"
    done = [json.loads(l) for l in open(cand_p)] if cand_p.exists() else []
    seen = {(c["type"], c["i"]) for c in done}
    fout = open(cand_p, "a")
    cache = {}

    def load(acc):
        if acc not in cache:
            cache.clear()
            cache[acc] = raw_text_and_tables(DATA / acc / "origin.htm")
        return cache[acc]

    rows = lst.sample(frac=1.0, random_state=a.seed).to_dict("records")
    by_comp = {}
    for r in lst.to_dict("records"):
        by_comp.setdefault(r["ticker"], []).append(r)
    for t in a.types:
        for i in range(a.cand_per_type):
            if (t, i) in seen:
                continue
            r = rows[(i * 4 + "T1T2T3T4".index(t) // 2) % len(rows)]
            try:
                text, tables = load(r["accession_number"])
            except Exception as e:  # noqa: BLE001
                print("parse fail", r["accession_number"], e); continue
            fy, comp = r["fiscal_year"], r["company"]
            excerpts = {}
            r2 = None
            if t == "T1":
                sec = section(text, rng.choice(["1", "7"]))
                s = rng.randrange(0, max(1, len(sec) - 7000))
                excerpts["A"] = sec[s: s + 7000]
            elif t == "T2":
                if not tables:
                    continue
                g = rng.choice(tables[len(tables) // 4:] or tables)
                excerpts["A"] = table_text(g)
            elif t == "T3":
                excerpts["A0"] = section(text, "1")[:6000]
                sec = section(text, "7")
                s = rng.randrange(0, max(1, len(sec) - 5000))
                excerpts["A"] = sec[s: s + 5000]
            else:
                same = rng.random() < 0.5
                if same:
                    pool = [x for x in by_comp[r["ticker"]] if x["fiscal_year"] == str(int(fy) - 1)]
                else:
                    pool = [x for x in lst.to_dict("records") if x["fiscal_year"] == fy and x["ticker"] != r["ticker"]]
                if not pool:
                    continue
                r2 = rng.choice(pool)
                try:
                    text2, _ = raw_text_and_tables(DATA / r2["accession_number"] / "origin.htm")
                except Exception:  # noqa: BLE001
                    continue
                _, tables2 = raw_text_and_tables(DATA / r2["accession_number"] / "origin.htm")
                key = rng.choice(["total revenue", "net income", "operating activities", "total assets", "income from operations"])
                pick = lambda ts: next((t for t in ts if key in " ".join(" ".join(x) for x in t).lower()), None)
                ta, tb = pick(tables), pick(tables2)
                if ta is None or tb is None:
                    continue
                excerpts["A"], excerpts["B"] = table_text(ta), table_text(tb)
                cache[r2["accession_number"] + "#t"] = text2
            prompt = COMMON + T_PROMPTS[t].format(company=comp, fy=fy, company2=(r2 or {}).get("company", ""),
                                                  fy2=(r2 or {}).get("fiscal_year", ""), end_a=__import__("datetime").date.fromisoformat(r["period_end"]).strftime("%B %Y"), end_full=r["period_end"])
            if t == "T3":
                prompt += f"\nBusiness description excerpt (for identifying the company only):\n{excerpts['A0']}\n\nExcerpt A (fiscal {fy}):\n{excerpts['A']}\n"
            elif t == "T4":
                prompt += (f"\nExcerpt A ({comp}, fiscal year ended {r['period_end']}):\n{excerpts['A']}\n\n"
                           f"Excerpt B ({r2['company']}, fiscal year ended {r2['period_end']}):\n{excerpts['B']}\n")
            else:
                prompt += f"\nExcerpt A ({comp}, fiscal year ended {r['period_end']}):\n{excerpts['A']}\n"
            out = call(cl, GEN, prompt)
            rec = {"type": t, "i": i, "accession": r["accession_number"], "company": comp, "ticker": r["ticker"], "fy": fy,
                   "period_end": r["period_end"], "url": r["primary_document_url"],
                   "accession2": (r2 or {}).get("accession_number"), "company2": (r2 or {}).get("company"),
                   "ticker2": (r2 or {}).get("ticker"), "fy2": (r2 or {}).get("fiscal_year"),
                   "url2": (r2 or {}).get("primary_document_url"), "raw": out, "checks": {}}
            try:
                g = json.loads(out)
                rec["question"], rec["answer"], rec["evidence"] = g["question"], g["answer"], g["evidence"]
            except Exception:  # noqa: BLE001
                rec["checks"]["json"] = False
                fout.write(json.dumps(rec) + "\n"); fout.flush(); continue
            # automatic checks against the raw filing text
            full = {"A": normalize(text), "B": normalize(cache.get((r2 or {}).get("accession_number", "") + "#t", ""))}
            exn = {k: normalize(v) for k, v in excerpts.items()}  # excerpts are rendered from the raw HTML too
            # every line of a quote (a table quote may join a header row with non-adjacent data rows) must occur verbatim
            ok_q = all(normalize(ln)[:400] in full.get(e.get("filing", "A"), "") or normalize(ln)[:400] in exn.get(e.get("filing", "A"), "")
                       for e in rec["evidence"] for ln in str(e.get("quote", "")).split("\n") if normalize(ln))
            ok_a = all(an and match(an, e.get("quote", "")) for e in rec["evidence"] for an in e.get("anchors", []))
            n_anch = sum(len(e.get("anchors", [])) for e in rec["evidence"])
            files = {e.get("filing") for e in rec["evidence"] if e.get("anchors")}
            comps, years = D.rule_extract(rec["question"])
            rec["checks"].update({
                "json": True, "quotes_in_raw": ok_q, "anchors_in_quotes": ok_a, "n_anchors": n_anch,
                "two_filings": (files == {"A", "B"}) if t == "T4" else True,
                "no_name": (not comps) if t == "T3" else True,
                "rule_years": years, "not_in_benchmark": normalize(rec["question"]) not in bench_q})
            auto = all(v for k, v in rec["checks"].items() if k not in ("rule_years", "n_anchors")) and n_anch > 0
            if auto:
                ev = "\n".join(f"[filing {e['filing']}] {e['quote']}  (anchors: {e.get('anchors')})" for e in rec["evidence"])
                tg = f"A = {comp} fiscal year ended {r['period_end']}" + (f"; B = {r2['company']} fiscal year ended {r2['period_end']}" if r2 else "")
                ck = call(cl, CHK, CHECK.format(q=rec["question"], a=rec["answer"], ev=ev, targets=tg), max_tokens=4000)
                try:
                    rec["checker"] = json.loads(ck)
                except Exception:  # noqa: BLE001
                    rec["checker"] = {"raw": ck}
            rec["auto_pass"] = auto
            rec["accepted"] = bool(auto and all(rec.get("checker", {}).get(k) is True
                                                for k in ("identifies", "answerable", "anchors_ok", "unambiguous")))
            fout.write(json.dumps(rec) + "\n"); fout.flush()
            print(t, i, "auto", auto, "accepted", rec["accepted"], flush=True)
    fout.close()

    # accepted → benchmark schema (first per-type in candidate order)
    cands = [json.loads(l) for l in open(cand_p)]
    acc_rows, sheet = [], []
    lv = {"T1": 1, "T2": 2, "T3": 3, "T4": 4}
    for t in ["T1", "T2", "T3", "T4"]:
        keep = [c for c in cands if c["type"] == t and c.get("accepted")][: a.per_type]
        for c in keep:
            accs = {"A": c["accession"], "B": c.get("accession2")}
            gold = [c["accession"]] + ([c["accession2"]] if t == "T4" else [])
            anchors = []
            for e in c["evidence"]:
                for an in e.get("anchors", []):
                    if an not in anchors:
                        anchors.append(an)
            ctx = {"DOC1": "\n".join(e["quote"] for e in c["evidence"] if e.get("filing", "A") == "A")}
            if t == "T4":
                ctx["DOC2"] = "\n".join(e["quote"] for e in c["evidence"] if e.get("filing") == "B")
            qid = f"IND_{t}_{c['i']:03d}_{c['accession']}"
            acc_rows.append({"qid": qid, "level": lv[t], "type": t, "query": c["question"], "answer_gt": c["answer"],
                             "must_include": anchors, "relevant_doc_ids": gold, "doc": {"accession": c["accession"]},
                             "doc2": {"accession": c.get("accession2")} if t == "T4" else {}, "contexts": ctx,
                             "doc_company": c["company"], "doc_year": c["fy"],
                             "doc2_company": c.get("company2") if t == "T4" else None, "doc2_year": c.get("fy2") if t == "T4" else None,
                             "evidence": [{"evidence_id": f"E{j+1}", "accession_id": accs[e.get('filing', 'A')], "anchor": an,
                                           "source_quote": e["quote"]} for j, e in enumerate(c["evidence"]) for an in e.get("anchors", [])],
                             "notes": f"independent {t}"})
            sheet.append({"qid": qid, "type": t, "question": c["question"], "answer": c["answer"],
                          "quotes": " || ".join(f"[{e.get('filing','A')}] {e['quote']}" for e in c["evidence"]),
                          "anchors": " | ".join(anchors), "accession": c["accession"], "url": c["url"],
                          "accession2": c.get("accession2") or "", "url2": c.get("url2") or "",
                          "expert_valid(Y/N)": "", "expert_comment": ""})
    with open(OUT / "independent_qa.jsonl", "w") as f:
        for r in acc_rows:
            f.write(json.dumps(r) + "\n")
    with open(OUT / "independent_review_sheet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0])); w.writeheader(); w.writerows(sheet)
    from collections import Counter
    print("candidates", Counter(c["type"] for c in cands), "auto", Counter(c["type"] for c in cands if c.get("auto_pass")),
          "accepted", Counter(c["type"] for c in cands if c.get("accepted")), "kept", Counter(r["type"] for r in acc_rows))


if __name__ == "__main__":
    main()
