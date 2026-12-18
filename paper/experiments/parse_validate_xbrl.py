"""Automatic validation of the SDC parsing.

(1) XBRL facts: re-extract every inline XBRL fact from the raw filing (origin.htm) with an independent parser (lxml) and compare it
    with the facts the SDC pipeline stored (parsed/xbrl_facts.ndjson): concept, period, dimensions, unit, value (scale and sign applied).
    Sample: 30 filings, 3 per fiscal year (seed 0).
(2) Text preservation: is each benchmark evidence quote (taken from the flat CFT) still present in the SDC text of the same filing?
    Normalized lexical matching (every benchmark question).
(3) Item coverage: share of filings whose SDC has Items 1, 1A, 7, and 8 (financial statements).
Output: results/paper/parse_validation.json
  python paper/experiments/parse_validate_xbrl.py
"""
import glob, json, random, re, sys
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from lxml import etree
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import CACHE_DIR, FILINGS_DIR, PAPER_RESULTS  # noqa: E402

SRC_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_ROOT))
DATA = FILINGS_DIR
OUT = PAPER_RESULTS / "parse_validation.json"
from evidence import corpus_path  # noqa: E402
CACHE = str(CACHE_DIR)


def local(tag):
    return tag.split("}")[-1] if "}" in tag else tag.split(":")[-1]


def cname(c):
    """concept local name: the stored facts write company-extension prefixes as the namespace URI (e.g. www.copart.com/20240731:X),
    the raw filing as the prefix (cprt:X); standard prefixes are kept."""
    c = c or ""
    pre, _, loc = c.rpartition(":")
    return c if pre in ("us-gaap", "dei", "srt", "ecd", "country", "currency", "exch", "stpr", "naics", "sic") else "ext:" + loc


def num(text, fmt, scale, sign):
    t = (text or "").strip()
    f = (fmt or "").lower()
    if "zerodash" in f or "fixed-zero" in f or t in ("—", "–", "-", ""):
        v = Decimal(0)
    else:
        t = re.sub(r"[^\d.,]", "", t)
        if "comma-decimal" in f or "numcommadecimal" in f:
            t = t.replace(".", "").replace(" ", "").replace(",", ".")
        else:
            t = t.replace(",", "").replace(" ", "")
        try:
            v = Decimal(t)
        except InvalidOperation:
            return None
    v = v * (Decimal(10) ** int(scale or 0))
    return -v if sign == "-" else v


def raw_facts(path):
    parser = etree.XMLParser(recover=True, huge_tree=True)
    root = etree.parse(str(path), parser).getroot()
    ctx, units = {}, {}
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        n = local(el.tag)
        if n == "context":
            per, dims = {}, []
            for c in el.iter():
                if not isinstance(c.tag, str):
                    continue
                cn = local(c.tag)
                if cn in ("instant", "startDate", "endDate"):
                    per[cn] = (c.text or "").strip()
                elif cn in ("explicitMember", "typedMember"):
                    dims.append((c.get("dimension"), (c.text or "").strip() if cn == "explicitMember" else "typed"))
            p = ("instant", per.get("instant")) if "instant" in per else ("duration", per.get("startDate"), per.get("endDate"))
            ctx[el.get("id")] = (p, frozenset(dims))
        elif n == "unit":
            ms = [local((m.text or "").strip()).lower() for m in el.iter() if isinstance(m.tag, str) and local(m.tag) == "measure"]
            units[el.get("id")] = "/".join(ms)
    facts = set()
    nonnum = set()
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        n = local(el.tag)
        if n == "nonFraction":
            c = ctx.get(el.get("contextRef"))
            if c is None:
                continue
            if el.get("{http://www.w3.org/2001/XMLSchema-instance}nil") == "true":
                continue
            v = num("".join(el.itertext()), el.get("format"), el.get("scale"), el.get("sign"))
            if v is None:
                continue
            facts.add((cname(el.get("name")), c[0], c[1], units.get(el.get("unitRef"), ""), v.normalize()))
        elif n == "nonNumeric":
            c = ctx.get(el.get("contextRef"))
            if c is not None:
                nonnum.add((cname(el.get("name")), c[0], c[1]))
    return facts, nonnum


def stored_facts(path):
    facts, nonnum = set(), set()
    for line in open(path):
        r = json.loads(line)
        if r.get("period_type") == "instant":
            p = ("instant", r.get("period_instant"))
        else:
            p = ("duration", r.get("period_start"), r.get("period_end"))
        dims = frozenset((d.get("axis"), d.get("member")) for d in (r.get("dimensions") or []))
        if r.get("numeric_value") is not None and r.get("unit") is not None:
            try:
                v = Decimal(str(r.get("value"))).normalize()
            except InvalidOperation:
                v = Decimal(str(r["numeric_value"])).normalize()
            u = "/".join(local(x).lower() for x in re.split(r"\s*/\s*", str(r.get("unit"))))
            facts.add((cname(r["concept"]), p, dims, u, v))
        else:
            nonnum.add((cname(r["concept"]), p, dims))
    return facts, nonnum


def xbrl_check(n_per_year=3, seed=0):
    import pandas as pd
    lst = pd.read_csv(Path(__file__).resolve().parents[1] / "ESM_2.csv", dtype=str).rename(columns={"period_end_calendar_year": "fiscal_year"})
    rng = random.Random(seed)
    sample = []
    for y, g in lst.groupby("fiscal_year"):
        accs = sorted(g.accession_number)
        sample += rng.sample(accs, min(n_per_year, len(accs)))
    tot = Counter()
    per = []
    for acc in sample:
        d = DATA / acc
        if not (d / "parsed" / "xbrl_facts.ndjson").exists():
            per.append({"acc": acc, "missing": True}); continue
        rf, rn = raw_facts(d / "origin.htm")
        sf, sn = stored_facts(d / "parsed" / "xbrl_facts.ndjson")
        key = lambda f: f[:3]
        rk = defaultdict(set); [rk[key(f)].add(f) for f in rf]
        sk = defaultdict(set); [sk[key(f)].add(f) for f in sf]
        exact = len(rf & sf)
        key_match = len(set(rk) & set(sk))
        val_ok = sum(1 for k in set(rk) & set(sk) if {f[4] for f in rk[k]} & {f[4] for f in sk[k]})
        unit_ok = sum(1 for k in set(rk) & set(sk) if {f[3] for f in rk[k]} & {f[3] for f in sk[k]})
        c = {"raw": len(rf), "stored": len(sf), "exact": exact, "raw_keys": len(rk), "stored_keys": len(sk), "key_match": key_match,
             "value_ok": val_ok, "unit_ok": unit_ok, "raw_nonnum": len(rn), "stored_nonnum": len(sn), "nonnum_match": len(rn & sn)}
        tot.update(c)
        per.append({"acc": acc, **c})
    res = {"n_filings": len(sample), "totals": dict(tot),
           "recall_exact": tot["exact"] / max(1, tot["raw"]), "precision_exact": tot["exact"] / max(1, tot["stored"]),
           "key_recall": tot["key_match"] / max(1, tot["raw_keys"]), "key_precision": tot["key_match"] / max(1, tot["stored_keys"]),
           "value_agreement": tot["value_ok"] / max(1, tot["key_match"]), "unit_agreement": tot["unit_ok"] / max(1, tot["key_match"]),
           "nonnumeric_recall": tot["nonnum_match"] / max(1, tot["raw_nonnum"]), "per_filing": per}
    return res


def text_check():
    import src.config_sllm_local as cfg
    from src.evaluation.qa import load_pass_v2_sampled
    from src.evaluation.metrics import _match_phrase
    qa, _ = load_pass_v2_sampled(cfg.QA_DIR, cfg.SAMPLE_PER_LEVEL)
    docs = {}
    need = {d for q in qa for d in q.get("relevant_doc_ids") or []}
    items = defaultdict(set)
    for line in open(corpus_path("contents_all", CACHE)):
        r = json.loads(line)
        items[r.get("doc_id")].add(r.get("item_id") or "")
        if r.get("doc_id") in need:
            docs.setdefault(r["doc_id"], []).append(r.get("text", ""))
    full = {d: "\n".join(t) for d, t in docs.items()}
    n_q = n_ok = n_a = n_aok = 0
    for q in qa:
        ctxs = q.get("contexts") or {}
        acc = {"DOC1": (q.get("doc") or {}).get("accession"), "DOC2": (q.get("doc2") or {}).get("accession")}
        for k, src in acc.items():
            if not src or k not in ctxs:
                continue
            # the anchors that occur in this context must also occur in the SDC text of the same filing
            for m in q.get("must_include") or []:
                if _match_phrase(m, ctxs[k]):
                    n_a += 1
                    n_aok += bool(_match_phrase(m, full.get(src, "")))
        n_q += 1
        n_ok += all(_match_phrase(m, "\n".join(full.get(d, "") for d in (q.get("relevant_doc_ids") or [])))
                    for m in q.get("must_include") or [])
    want = {"item_1": "Item 1", "item_1a": "Item 1A", "item_7": "Item 7", "financial_statements": "Item 8 / financial statements"}
    allitems = Counter(i for s in items.values() for i in s)
    cov = {v: sum(1 for s in items.values() if k in s) / len(items) for k, v in want.items()}
    return {"anchors_checked": n_a, "anchors_preserved": n_aok, "anchor_preservation": n_aok / max(1, n_a),
            "questions": n_q, "questions_all_anchors_in_sdc": n_ok / max(1, n_q), "item_coverage": cov,
            "n_filings_items": len(items), "item_ids_top": allitems.most_common(30)}


if __name__ == "__main__":
    out = {"xbrl": xbrl_check(), "text": text_check()}
    OUT.write_text(json.dumps(out, indent=1, default=str))
    x, t = out["xbrl"], out["text"]
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items() if k != "per_filing"})
    print({k: v for k, v in t.items() if k != "item_ids_top"})
