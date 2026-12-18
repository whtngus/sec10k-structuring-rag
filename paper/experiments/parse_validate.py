"""Parsing validation beyond XBRL facts (Experiment B), on the same 30-filing sample as parse_validate_xbrl.py (3 per
fiscal year, seed 0).

(1) Item boundaries: the raw filing text (lxml rendering of origin.htm) is normalized, and each SDC section of Items 1,
    1A, 7 and 7A is located in it by its first and last 150 normalized characters. start_ok: the section starts within
    60 characters after an occurrence of its own Item heading. end_ok: an Item heading (any Item, or PART / SIGNATURES)
    begins within 400 characters after the section ends. Item 8 is not checked, because the SDC assembles it from the
    financial-statement pages wherever they are placed.
(2) Table geometry: 100 SDC tables drawn at random (seed 0) from Items 7 and 8 of the 30 filings. Each is aligned with
    the raw <table> that shares the most cell texts; rowspan/colspan are expanded in the raw grid. We report
    cell-text recall and precision (multisets of normalized non-empty cells), row agreement (rows whose ordered cell
    texts are identical, after joining the '$' / ')' / '%' fragments that SEC tables put in separate cells), and
    column consistency (share of cells whose SDC column maps to the same raw logical column as the table's majority
    mapping).
(3) Summary faithfulness: 30 Item summaries (Items 1, 1A, 7; seed 0) are judged against the Item text by
    gemini-3.1-pro-preview (a different model from the summarizer, gemini-2.5-flash): share of summary statements
    supported by the Item text, and statements that are unsupported or contradicted. LLM-judged, not expert-judged.
Output: results/paper/parse_validation_v5.json
  python paper/experiments/parse_validate.py [--boundaries]   (--boundaries: re-run only (1) and (3))
"""
import json, random, re, sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import FILINGS_DIR, PAPER_RESULTS  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from evidence import normalize  # noqa: E402

DATA = FILINGS_DIR
OUT = PAPER_RESULTS / "parse_validation_v5.json"
HEAD = {"item_1": r"item\s*1\s*[\.:\-–—]?\s*business", "item_1a": r"item\s*1a\s*[\.:\-–—]?\s*risk\s*factors",
        "item_1b": r"item\s*1b", "item_2": r"item\s*2\s*[\.:\-–—]?\s*propert", "item_7": r"item\s*7\s*[\.:\-–—]?\s*management",
        "item_7a": r"item\s*7a", "item_8": r"item\s*8\s*[\.:\-–—]?\s*financial", "item_9": r"item\s*9\s*[\.:\-–—]?\s*changes"}
ORDER = ["item_1", "item_1a", "item_1b", "item_2", "item_7", "item_7a", "item_8", "item_9"]


def sample30():
    import pandas as pd
    lst = pd.read_csv(HERE.parent / "ESM_2.csv", dtype=str).rename(columns={"period_end_calendar_year": "fiscal_year"})
    rng = random.Random(0)
    out = []
    for y, g in lst.groupby("fiscal_year"):
        out += rng.sample(sorted(g.accession_number), min(3, len(g)))
    return out


def raw_doc(path):
    from lxml import html as LH
    doc = LH.parse(str(path)).getroot()
    for bad in doc.xpath("//script|//style|//*[local-name()='header']"):
        bad.getparent().remove(bad)
    return doc


def raw_text(doc):
    import copy
    d = copy.deepcopy(doc)
    for el in d.iter("p", "div", "tr", "li", "br", "h1", "h2", "h3", "h4", "table"):
        el.tail = "\n" + (el.tail or "")
    for el in d.iter("td", "th"):
        el.tail = " " + (el.tail or "")
    return d.text_content()


def headings(nt):
    """position (in normalized text) of the body heading of each Item: the last occurrence followed by >= 1,500 chars
    before the next Item heading of any kind."""
    allpos = sorted((m.start(), k) for k, p in HEAD.items() for m in re.finditer(p, nt))
    pos = {}
    for i, (s, k) in enumerate(allpos):
        nxt = allpos[i + 1][0] if i + 1 < len(allpos) else len(nt)
        if nxt - s >= 1500:
            pos[k] = s  # keep the last qualifying occurrence
    return pos


def item_text(sec):
    parts = []
    blocks = sec if isinstance(sec, list) else sec.get("value", [])
    for b in blocks:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            parts.append(b.get("value", ""))
        elif b.get("type") == "table":
            for r in (b["value"].get("headers") or []) + (b["value"].get("rows") or []):
                parts.append(" ".join(c.get("v", "") for c in r))
    return "\n".join(parts)


ANY_HEAD = re.compile(r"(?:part [iv]+ )?item\s*\d{1,2}[a-c]?\b|signatures\b|part [iv]+\b")


def boundary_check(acc):
    """SDC section [s, e) located in the raw text. start_ok: the section starts at an occurrence of its own Item heading
    (within 60 characters). end_ok: an Item heading (any Item, or PART / SIGNATURES) begins within 400 characters after
    the section ends, i.e. the section stops where the next part of the filing starts. Item 8 is not checked, because
    the SDC assembles it from the financial-statement pages wherever they are placed."""
    c = json.load(open(DATA / acc / "parsed" / "contents.json"))["contents"]
    nt = normalize(raw_text(raw_doc(DATA / acc / "origin.htm")))
    res = {}
    for item in ["item_1", "item_1a", "item_7", "item_7a"]:
        if item not in c:
            res[item] = {"present": False}; continue
        st = normalize(item_text(c[item]))
        head, tail = st[:150], st[-150:]
        ps = nt.find(head)
        pe = nt.find(tail, max(ps, 0)) if ps >= 0 else nt.rfind(tail)
        own = [m.start() for m in re.finditer(HEAD[item], nt)]
        start_ok = ps >= 0 and any(0 <= ps - o <= 60 for o in own)
        after = nt[pe + len(tail): pe + len(tail) + 400] if pe >= 0 else ""
        end_ok = pe >= 0 and (bool(ANY_HEAD.search(after)) or pe + len(tail) >= len(nt) - 200)
        res[item] = {"present": True, "raw_heading": True, "start_ok": bool(start_ok), "end_ok": bool(end_ok),
                     "found_start": ps >= 0, "found_end": pe >= 0, "chars": len(st)}
    return res


def frag_join(cells):
    out = []
    for t in cells:
        t = t.strip()
        if not t:
            continue
        if out and (t in (")", "%", ")%") or out[-1] in ("$", "(", "$(")):
            out[-1] = out[-1] + t
        else:
            out.append(t)
    return [normalize(x) for x in out if normalize(x)]


def raw_tables(doc):
    out = []
    for t in doc.xpath("//table"):
        grid, spans = [], {}
        for ri, tr in enumerate(t.xpath(".//tr")):
            row, ci = [], 0
            for td in tr.xpath("./td|./th"):
                while (ri, ci) in spans:
                    row.append((ci, spans.pop((ri, ci)))); ci += 1
                txt = re.sub(r"\s+", " ", "".join(td.itertext())).strip()
                cs, rs = int(td.get("colspan", 1) or 1), int(td.get("rowspan", 1) or 1)
                for k in range(cs):
                    row.append((ci + k, txt if k == 0 else ""))
                    for r2 in range(1, rs):
                        spans[(ri + r2, ci + k)] = txt if k == 0 else ""
                ci += cs
            grid.append(row)
        # drop empty rows, then empty logical columns
        grid = [r for r in grid if any(x.strip() for _, x in r)]
        used = sorted({c for r in grid for c, x in r if x.strip() and x.strip() not in ("$", ")", "%")})
        remap = {c: i for i, c in enumerate(used)}
        out.append([[(remap.get(c), x) for c, x in r if x.strip()] for r in grid])
    return out


def sdc_tables(c):
    out = []
    for key in ["item_7", "financial_statements"]:
        for b in (c.get(key) or {}).get("value", []):
            if b.get("type") == "table":
                rows = (b["value"].get("headers") or []) + (b["value"].get("rows") or [])
                g = [[(cell.get("pos", {}).get("col"), cell.get("v", "")) for cell in r if str(cell.get("v", "")).strip()] for r in rows]
                g = [r for r in g if r]
                if len(g) >= 2:
                    out.append((key, g))
    return out


def geometry(sdc, raws):
    sc = Counter(normalize(x) for r in sdc for _, x in r if normalize(x))
    best, bo = None, 0
    for g in raws:
        rc = Counter(normalize(x) for r in g for _, x in r if normalize(x))
        o = sum((sc & rc).values())
        if o > bo:
            best, bo, brc = g, o, rc
    if best is None:
        return None
    s_rows = [tuple(frag_join([x for _, x in r])) for r in sdc]
    r_rows = [tuple(frag_join([x for _, x in r])) for r in best]
    sm = SequenceMatcher(a=s_rows, b=r_rows, autojunk=False)
    same_rows = sum(b.size for b in sm.get_matching_blocks())
    # column consistency over cells in identical rows
    pairs = []
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            sr, rr = sdc[blk.a + k], best[blk.b + k]
            st = [(c, normalize(x)) for c, x in sr if normalize(x)]
            rt = [(c, normalize(x)) for c, x in rr if normalize(x)]
            for (c1, x1), (c2, x2) in zip(st, rt):
                if x1 == x2:
                    pairs.append((c1, c2))
    maj = {}
    for c1, c2 in pairs:
        maj.setdefault(c1, Counter())[c2] += 1
    cons = sum(maj[c1].most_common(1)[0][1] for c1 in maj)
    return {"sdc_cells": sum(sc.values()), "raw_cells": sum(brc.values()), "common_cells": bo,
            "cell_recall": bo / max(1, sum(brc.values())), "cell_precision": bo / max(1, sum(sc.values())),
            "sdc_rows": len(s_rows), "raw_rows": len(r_rows), "same_rows": same_rows,
            "row_agreement": same_rows / max(1, max(len(s_rows), len(r_rows))),
            "col_pairs": len(pairs), "col_consistent": cons}


SUMM_PROMPT = """You check a machine-written summary of one Item of an SEC 10-K filing against the Item text.
Split the summary into its individual factual statements. For each statement decide: SUPPORTED (stated in or directly implied by the Item text), UNSUPPORTED (not in the text), or CONTRADICTED (conflicts with the text).
Output JSON only: {{"n_statements": int, "supported": int, "unsupported": int, "contradicted": int, "problems": [str, ...]}}

Item text:
{text}

Summary:
{summary}"""


def summary_check(sample, n=30):
    import os
    sys.path.insert(0, str(HERE))
    from build_indep import client, call
    cl = client()
    rng = random.Random(0)
    pool = []
    for acc in sample:
        p = DATA / acc / "refined" / "summaries.json"
        if not p.exists():
            continue
        s = json.load(open(p)).get("item_summaries", {})
        for it in ["item_1", "item_1a", "item_7"]:
            if it in s:
                pool.append((acc, it))
    pick = rng.sample(pool, min(n, len(pool)))
    out = []
    for acc, it in pick:
        s = json.load(open(DATA / acc / "refined" / "summaries.json"))["item_summaries"][it]["value"]
        summ = json.dumps(s, ensure_ascii=False) if not isinstance(s, str) else s
        c = json.load(open(DATA / acc / "parsed" / "contents.json"))["contents"]
        txt = item_text(c.get(it, {}))[:180000]
        cp = OUT.with_name("summary_judge_cache.json")
        cache = json.loads(cp.read_text()) if cp.exists() else {}
        k = f"{acc}|{it}"
        if k not in cache:
            cache[k] = call(cl, "gemini-3.1-pro-preview", SUMM_PROMPT.format(text=txt, summary=summ), max_tokens=8000)
            cp.write_text(json.dumps(cache))
        r = cache[k]
        try:
            j = json.loads(r)
        except Exception:  # noqa: BLE001
            j = {"raw": r[:300]}
        if isinstance(j, list):
            j = next((x for x in j if isinstance(x, dict)), {"raw": str(j)[:300]})
        out.append({"acc": acc, "item": it, "text_chars": len(txt), **j})
        print("summary", acc, it, {k: j.get(k) for k in ("n_statements", "supported", "unsupported", "contradicted")}, flush=True)
    ok = [x for x in out if isinstance(x.get("n_statements"), int) and x["n_statements"] > 0]
    tot = Counter()
    for x in ok:
        tot.update({k: x[k] for k in ("n_statements", "supported", "unsupported", "contradicted")})
    return {"n_items": len(out), "n_judged": len(ok), "totals": dict(tot),
            "supported_share": tot["supported"] / max(1, tot["n_statements"]),
            "items_fully_supported": sum(x["supported"] == x["n_statements"] for x in ok), "per_item": out}


def main():
    sample = sample30()
    only_bd = "--boundaries" in sys.argv
    res = json.loads(OUT.read_text()) if only_bd and OUT.exists() else {}
    res["sample"] = sample
    # (1) boundaries
    bd = {}
    for acc in sample:
        try:
            bd[acc] = boundary_check(acc)
        except Exception as e:  # noqa: BLE001
            bd[acc] = {"error": str(e)}
        print("boundary", acc, {k: (v.get("start_ok"), v.get("end_ok")) for k, v in bd[acc].items() if isinstance(v, dict)}, flush=True)
    agg = {}
    for it in ["item_1", "item_1a", "item_7", "item_7a"]:
        vs = [b[it] for b in bd.values() if isinstance(b.get(it), dict) and b[it].get("present") and b[it].get("raw_heading")]
        agg[it] = {"n": len(vs), "start_ok": sum(v["start_ok"] for v in vs), "end_ok": sum(v["end_ok"] for v in vs),
                   "present_in_sdc": sum(1 for b in bd.values() if isinstance(b.get(it), dict) and b[it].get("present"))}
    res["boundaries"] = {"per_item": agg, "per_filing": bd}
    print("boundaries", agg, flush=True)
    if only_bd:
        res["summaries"] = summary_check(sample)
        OUT.write_text(json.dumps(res, indent=1, default=str))
        print("summaries", {k: v for k, v in res["summaries"].items() if k != "per_item"}); return
    # (2) table geometry
    rng = random.Random(0)
    allt = []
    for acc in sample:
        c = json.load(open(DATA / acc / "parsed" / "contents.json"))["contents"]
        allt += [(acc, k, g) for k, g in sdc_tables(c)]
    pick = rng.sample(allt, min(100, len(allt)))
    geo, rawc = [], {}
    for acc, k, g in sorted(pick, key=lambda x: x[0]):
        if acc not in rawc:
            rawc.clear(); rawc[acc] = raw_tables(raw_doc(DATA / acc / "origin.htm"))
        r = geometry(g, rawc[acc])
        geo.append({"acc": acc, "item": k, **(r or {"unmatched": True})})
    ok = [x for x in geo if "cell_recall" in x]
    T = Counter()
    for x in ok:
        T.update({k: x[k] for k in ("sdc_cells", "raw_cells", "common_cells", "sdc_rows", "raw_rows", "same_rows", "col_pairs", "col_consistent")})
    res["tables"] = {"n_tables": len(geo), "n_matched": len(ok), "totals": dict(T),
                     "cell_recall": T["common_cells"] / max(1, T["raw_cells"]), "cell_precision": T["common_cells"] / max(1, T["sdc_cells"]),
                     "row_agreement": T["same_rows"] / max(1, max(T["sdc_rows"], T["raw_rows"])),
                     "col_consistency": T["col_consistent"] / max(1, T["col_pairs"]),
                     "tables_all_rows_identical": sum(x["same_rows"] == x["sdc_rows"] == x["raw_rows"] for x in ok),
                     "per_table": geo}
    print("tables", {k: v for k, v in res["tables"].items() if k != "per_table"}, flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    # (3) summaries
    res["summaries"] = summary_check(sample)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print("summaries", {k: v for k, v in res["summaries"].items() if k != "per_item"})
    print("boundaries", agg)


if __name__ == "__main__":
    main()
