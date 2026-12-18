"""Evidence matching: numeric-boundary-, sign-, decimal-, unit- and source-aware anchor matching.

Used for every reported evidence metric (SEH, EC). Plain substring containment after removing spaces and punctuation
would accept '12.6' inside '112.65', '-1,200' as '1,200', '10%' inside '10 million', and '10' inside '2010'; the
rules below rule these out.

Normalization (both sides): NFKC, lower case, unicode dashes/minus -> '-', currency symbols removed, thousands commas
inside numbers removed, accounting negatives '(1,200)' -> '-1200', '.' kept only between digits, '-' kept only as a
sign directly before a digit, '%' attached to its number, every other character -> space, whitespace collapsed.

Match: the anchor's token sequence must occur contiguously in the text. Numeric edge tokens need a numeric boundary
(no digit or '.digit' continuing the number), so '12.6' does not match '112.65' and '10' does not match '2010'.
A signed anchor ('-1200') needs the sign in the text; an unsigned anchor also matches a signed occurrence (the anchor
quotes the magnitude). '10%' needs the '%'. Alphabetic edge tokens may be a prefix/suffix of a longer word
(e.g. 'share' in 'shares'). Scaled amounts are matched by value: '1.2 billion' = '1,200 million'.
Matching is done per retrieved candidate (with its context window), never across the concatenation of candidates.

Evidence objects: for every gold filing f and anchor a that occurs (by this matcher) in the generation context of f,
the object (f, a) must be retrieved from f. An anchor that occurs in both L4 contexts therefore yields two objects
and must be recovered from both filings. An anchor that occurs in no generation context yields one object that any
gold filing can satisfy (counted in the audit).
"""
import re
import unicodedata
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from src.paths import CACHE_DIR  # noqa: E402

_DASH = dict.fromkeys(map(ord, "‐‑‒–—―−﹣－"), "-")
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_NUMTOK = re.compile(r"^-?\d+(?:\.\d+)?%?$")


def normalize(s):
    s = unicodedata.normalize("NFKC", str(s or "")).lower().translate(_DASH)
    s = re.sub(r"[$€£¥]", " ", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)          # 1,234,567 needs two passes
    s = re.sub(r"\(\s*(\d[\d.]*)\s*\)", r" -\1 ", s)         # (1200) -> -1200
    s = re.sub(r"(?<=\d)\s+%", "%", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)
    s = re.sub(r"-(?!\d)", " ", s)
    s = re.sub(r"(?<=[a-z0-9%])-(?=\d)", " -", s)
    s = re.sub(r"[^a-z0-9.%\- ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _num_pattern(tok):
    """numeric token: numeric boundaries on both sides; an unsigned anchor also matches a signed occurrence."""
    body = re.escape(tok) if tok.startswith("-") else r"-?" + re.escape(tok)
    right = "" if tok.endswith("%") else r"(?![0-9a-z]|\.[0-9])"
    return r"(?<![0-9.])" + body + right


def anchor_regex(anchor):
    toks = normalize(anchor).split(" ")
    toks = [t for t in toks if t]
    if not toks:
        return None
    parts = []
    for i, t in enumerate(toks):
        first, last = i == 0, i == len(toks) - 1
        if _NUMTOK.match(t):
            parts.append(_num_pattern(t))
        else:
            # inner alphabetic tokens must be whole words; edge tokens may be part of a longer word
            l = "" if first else r"(?<![a-z0-9])"
            r = "" if last else r"(?![a-z0-9])"
            parts.append(l + re.escape(t) + r)
    return re.compile(" ".join(parts))


_SCALED = re.compile(r"(-?\d+(?:\.\d+)?) ?(thousand|million|billion|trillion)\b")


def _scaled_values(ns):
    return {(round(float(m.group(1)) * _SCALE[m.group(2)], 2)) for m in _SCALED.finditer(ns)}


class Matcher:
    """Caches compiled anchors; texts are normalized once by the caller (norm_text)."""

    def __init__(self):
        self._rx = {}

    def rx(self, anchor):
        if anchor not in self._rx:
            na = normalize(anchor)
            sc = list(_SCALED.finditer(na))
            rest = _SCALED.sub(" ", na).strip() if sc else ""
            self._rx[anchor] = (anchor_regex(anchor), [round(float(m.group(1)) * _SCALE[m.group(2)], 2) for m in sc],
                                anchor_regex(rest) if rest else None, [m.group(1).startswith("-") for m in sc])
        return self._rx[anchor]

    def match_norm(self, anchor, ntext, text_scaled=None):
        rx, vals, rest_rx, neg = self.rx(anchor)
        if rx is None or not ntext:
            return False
        if rx.search(ntext):
            return True
        if vals:  # value equivalence for scaled amounts
            tv = text_scaled if text_scaled is not None else _scaled_values(ntext)
            if all(v in tv for v in vals) and (rest_rx is None or rest_rx.search(ntext)):
                return True
        return False

    def match(self, anchor, text):
        return self.match_norm(anchor, normalize(text))


M = Matcher()


def match(anchor, text):
    return M.match(anchor, text)


def evidence_objects(q, matcher=M, archive_tags_only=False):
    """[(source_accession or None, anchor)] — see module docstring. archive_tags_only=True skips the L3 rule below and
    returns the objects as the archive tags them (used only by the source-attribution audit, free_audit.py)."""
    gold = list(q.get("relevant_doc_ids") or [])
    ctxs = q.get("contexts") or {}
    acc = {"DOC1": (q.get("doc") or {}).get("accession"), "DOC2": (q.get("doc2") or {}).get("accession")}
    # the Claude-generated sets carry no doc/doc2 fields: DOC1/DOC2 are relevant_doc_ids[0]/[1] (checked on all records)
    for i, k in enumerate(["DOC1", "DOC2"]):
        if not acc[k] and len(gold) > i:
            acc[k] = gold[i]
    # An L3 record has one gold filing and two contexts from it; the archive tags only DOC1 with the accession, so
    # DOC2 is the same (single) gold filing. Without this rule its anchors would be "free" (any gold filing = the same
    # filing): 198 of 1,853 benchmark objects, with identical scores (free_audit.py).
    if len(gold) == 1 and not acc["DOC2"] and not archive_tags_only:
        acc["DOC2"] = gold[0]
    if len(gold) == 1 and not archive_tags_only and acc["DOC1"] == acc["DOC2"] == gold[0] and ctxs.get("DOC1") and ctxs.get("DOC2"):
        ctxs = {"DOC1": ctxs["DOC1"] + "\n" + ctxs["DOC2"]}
    nctx = {acc[k]: normalize(t) for k, t in ctxs.items() if acc.get(k) and t}
    objs = []
    for a in q.get("must_include") or []:
        srcs = [f for f, nt in nctx.items() if matcher.match_norm(a, nt)]
        if srcs:
            objs += [(f, a) for f in sorted(srcs)]
        else:
            objs.append((None, a))
    return objs, gold


# The cache directory also holds the 1,000- and 4,000-character chunk variants (chunk_eval.py), so glob(...)[0] is not
# safe; every script reads the 2,000/300 main corpora through this function.
CACHE_DIR = str(CACHE_DIR)
MAIN_CORPUS = {"cleaned_full": "corpus_cleaned_full_d34cb3b5003bfbf9b77af0b5ae0349bf5703b1fa.jsonl",
               "contents_all": "corpus_contents_all_ce6b99a16ebbd2f58f7b42c3eca905ff94b0ea9b.jsonl"}


def corpus_path(name, cache=CACHE_DIR):
    return f"{cache}/{MAIN_CORPUS[name]}"

# Benchmark records excluded from every reported result (Note S5). The Kraft Heinz record below takes the filing for
# the fiscal year ended 3 January 2016 (fiscal 2015) and answers a question about 2016 with the fiscal-2015 change; the
# corrected record would duplicate the existing L4_000028 record, so it is removed (799 -> 798; 799 kept in Table S18).
EXCLUDED_QIDS = frozenset({"0001637459-16-000100_L4_000065_59038f68"})
