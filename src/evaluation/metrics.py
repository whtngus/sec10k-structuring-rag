"""Evaluation metrics: doc_hit_any, doc_hit_strict (all relevant docs in top-K), must_include (fuzzy), qid.

When a QA item has relevant_doc_ids (or doc.accession), must_include is matched only against
the text of retrieved chunks from those documents (a keyword found in another document's chunk does not count).
Without relevant ids, it is matched against the text of all top-K chunks.
"""
import re
import string
import unicodedata
from typing import List, Optional

from .. import config

_WHITESPACE_TABLE = str.maketrans("", "", string.whitespace)

_ITEM_KEY_RE = re.compile(r"item_(\d+)([a-z]*)", re.IGNORECASE)


def _item_sort_key(item_id: str) -> tuple:
    """item_1→(1,""), item_1a→(1,"a"), item_10→(10,"") — SEC 10-K item order."""
    m = _ITEM_KEY_RE.match(item_id)
    if m:
        return (int(m.group(1)), m.group(2).lower())
    return (999, item_id)

_token_pat = re.compile(r"[a-zA-Z0-9]+")

_MULTIPLIERS = {
    "trillion": 1_000_000_000_000,
    "billion": 1_000_000_000,
    "million": 1_000_000,
    "thousand": 1_000,
    "t": 1_000_000_000_000,
    "b": 1_000_000_000,
    "m": 1_000_000,
    "k": 1_000,
}

_NUM_UNIT_RE = re.compile(
    r"[\$€£]?\s*"
    r"(-?\d[\d,]*\.?\d*)\s*"
    r"(trillion|billion|million|thousand|[tbmk])?\b",
    re.IGNORECASE,
)

_PLAIN_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _parse_number(s: str) -> Optional[float]:
    """Parse a number + unit from a string into an absolute value; None on failure."""
    s = s.strip().replace(",", "")
    m = _NUM_UNIT_RE.search(s)
    if not m:
        return None
    num_str, unit = m.group(1), (m.group(2) or "").lower()
    try:
        val = float(num_str.replace(",", ""))
    except ValueError:
        return None
    if unit and unit in _MULTIPLIERS:
        val *= _MULTIPLIERS[unit]
    return val


def _extract_all_numbers(text: str) -> set:
    """Extract all numbers in the text (with unit conversion) as a set of floats."""
    nums = set()
    for m in _NUM_UNIT_RE.finditer(text):
        num_str, unit = m.group(1), (m.group(2) or "").lower()
        try:
            val = float(num_str.replace(",", ""))
        except ValueError:
            continue
        if unit and unit in _MULTIPLIERS:
            val *= _MULTIPLIERS[unit]
        nums.add(val)
    return nums


def _numbers_match(phrase: str, text: str) -> bool:
    """Check whether the number + unit in the phrase is equivalent to a number + unit in the text."""
    phrase_nums = set()
    for m in _NUM_UNIT_RE.finditer(phrase):
        num_str, unit = m.group(1), (m.group(2) or "").lower()
        try:
            val = float(num_str.replace(",", ""))
        except ValueError:
            continue
        if unit and unit in _MULTIPLIERS:
            val *= _MULTIPLIERS[unit]
        phrase_nums.add(val)
    if not phrase_nums:
        return False
    text_nums = _extract_all_numbers(text)
    return phrase_nums.issubset(text_nums)


def _norm_text(s: str) -> str:
    if s is None:
        return ""
    # Apply Unicode compatibility normalization (NFKC) first for must_include matching
    s = unicodedata.normalize("NFKC", str(s))
    if config.NORMALIZE_LOWER:
        s = s.lower()
    if config.NORMALIZE_REMOVE_SPACES:
        s = s.translate(_WHITESPACE_TABLE)
    # Keep the decimal point '.' and strip other punctuation/odd characters so that
    # variants such as O'Reilly / O’Reilly, 1,234.56, self‐service still match.
    if config.NORMALIZE_REMOVE_SPACES:
        # Whitespace is already removed, so keep only '.' and alphanumerics.
        s = re.sub(r"[^0-9a-zA-Z.]+", "", s)
    else:
        s = re.sub(r"[^0-9a-zA-Z.\s]+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
    return s


def _tokens(s: str) -> set:
    s = s or ""
    if config.NORMALIZE_LOWER:
        s = s.lower()
    return set(_token_pat.findall(s))


def _match_phrase(phrase: str, text: str) -> bool:
    """must_include matching: (1) normalized substring match, (2) equivalent number + unit match."""
    if not phrase or not text:
        return False
    norm_phrase = _norm_text(phrase)
    norm_text_val = _norm_text(text)
    if norm_phrase and norm_phrase in norm_text_val:
        return True
    if _numbers_match(phrase, text):
        non_num = _NUM_UNIT_RE.sub("", phrase).strip()
        if not non_num or _norm_text(non_num) in norm_text_val:
            return True
    return False


def _match_phrases_batch(phrases: list, text: str) -> list:
    """Match several phrases against one text; normalizes the text and extracts numbers only once."""
    if not phrases:
        return []
    if not text:
        return [0] * len(phrases)
    norm_text_val = _norm_text(text)
    text_nums = _extract_all_numbers(text)
    hits = []
    for phrase in phrases:
        if not phrase:
            hits.append(0)
            continue
        norm_phrase = _norm_text(phrase)
        if norm_phrase and norm_phrase in norm_text_val:
            hits.append(1)
            continue
        phrase_nums = set()
        for m in _NUM_UNIT_RE.finditer(phrase):
            num_str, unit = m.group(1), (m.group(2) or "").lower()
            try:
                val = float(num_str.replace(",", ""))
            except ValueError:
                continue
            if unit and unit in _MULTIPLIERS:
                val *= _MULTIPLIERS[unit]
            phrase_nums.add(val)
        if phrase_nums and phrase_nums.issubset(text_nums):
            non_num = _NUM_UNIT_RE.sub("", phrase).strip()
            if not non_num or _norm_text(non_num) in norm_text_val:
                hits.append(1)
                continue
        hits.append(0)
    return hits


def _hit_ratio(phrases: list, text: str) -> float:
    if not phrases:
        return 0.0
    ok = sum(1 for p in phrases if _match_phrase(p, text))
    return ok / max(1, len(phrases))


def _get_relevant_doc_ids(qrow: dict) -> set:
    relevant = set(qrow.get("relevant_doc_ids") or [])
    if not relevant:
        doc = qrow.get("doc") or {}
        acc = doc.get("accession")
        if acc:
            relevant.add(acc)
    return relevant


def _doc_hit_strict(relevant_doc_ids: set, doc_ids_in_topk: list) -> float:
    """Unlike doc_hit_any: with several relevant documents, **all** must be in the top-K doc_ids to score 1.
    0 if relevant_doc_ids is empty (doc_hit_any is also 0 in that case)."""
    if not relevant_doc_ids:
        return 0.0
    top_docs = {d for d in doc_ids_in_topk if d}
    return 1.0 if relevant_doc_ids.issubset(top_docs) else 0.0


def _relevant_cand_indices(cands: list, relevant_doc_ids: set) -> Optional[List[int]]:
    """If the QA item has relevant doc ids, use only candidates from those documents; otherwise None → all candidates."""
    if not relevant_doc_ids:
        return None
    return [i for i, c in enumerate(cands) if c.get("doc_id", "") in relevant_doc_ids]


def eval_metrics_for_slice(qrow: dict, cands_slice: list) -> dict:
    must_include = qrow.get("must_include") or []
    relevant_doc_ids = _get_relevant_doc_ids(qrow)
    texts = [c.get("text", "") for c in cands_slice]
    docs = [c.get("doc_id", "") for c in cands_slice]
    doc_hit_any = 1.0 if any(d in relevant_doc_ids for d in docs) else 0.0
    rel_ix = _relevant_cand_indices(cands_slice, relevant_doc_ids)
    if rel_ix is not None:
        joined = "\n\n".join(cands_slice[i].get("text", "") for i in rel_ix) if rel_ix else ""
    else:
        joined = "\n\n".join(texts) if texts else ""
    mi_hits = [1 if _match_phrase(p, joined) else 0 for p in must_include]
    mi_ratio = sum(mi_hits) / max(1, len(must_include)) if must_include else 0.0
    mi_strict = 1.0 if (must_include and mi_ratio >= 0.999) else (0.0 if must_include else 0.0)
    dhs = _doc_hit_strict(relevant_doc_ids, docs)
    return {
        "doc_hit_any": float(doc_hit_any),
        "doc_hit_strict": float(dhs),
        "must_include_strict_hit": float(mi_strict),
        "must_include_hit_ratio": float(mi_ratio),
        "must_include_hits": mi_hits,
    }


def qid_of(q: dict) -> str:
    return q.get("qid", "") or str(hash(q.get("query", "")))


# ── Context Expansion ──
def build_expansion_index(corpus_rows: list) -> dict:
    """Sort chunks within each (doc_id, item_id) group and build the per-document item order."""
    from collections import defaultdict
    groups = defaultdict(list)
    for row in corpus_rows:
        key = (row.get("doc_id", ""), row.get("item_id") or "")
        groups[key].append(row)
    for key in groups:
        groups[key].sort(key=lambda r: r.get("chunk_id", ""))
    chunk_id_to_pos = {}
    for key, rows in groups.items():
        for pos, row in enumerate(rows):
            chunk_id_to_pos[row["chunk_id"]] = (key, pos)
    doc_item_set: dict = {}
    for row in corpus_rows:
        doc_id = row.get("doc_id", "")
        if not doc_id:
            continue
        item_id = row.get("item_id") or ""
        s = doc_item_set.setdefault(doc_id, set())
        s.add(item_id)
    doc_item_order = {
        doc_id: sorted(items, key=_item_sort_key)
        for doc_id, items in doc_item_set.items()
    }
    return {"groups": dict(groups), "c2p": chunk_id_to_pos, "doc_item_order": doc_item_order}


def _gather_adjacent_item_texts(
    doc_id: str,
    cur_item: str,
    need_chars: int,
    groups: dict,
    doc_order: dict,
    direction: str,
) -> List[str]:
    """Collect up to need_chars characters of chunk text from the previous/next item in the same document."""
    if need_chars <= 0 or not doc_id:
        return []
    order = doc_order.get(doc_id)
    if not order:
        return []
    cur = cur_item if cur_item is not None else ""
    try:
        ix = order.index(cur)
    except ValueError:
        return []
    out: List[str] = []
    collected = 0
    if direction == "prev":
        for j in range(ix - 1, -1, -1):
            if collected >= need_chars:
                break
            g = groups.get((doc_id, order[j]))
            if not g:
                continue
            for row in reversed(g):
                t = row.get("text", "")
                if not t:
                    continue
                out.insert(0, t)
                collected += len(t)
                if collected >= need_chars:
                    break
    else:
        for j in range(ix + 1, len(order)):
            if collected >= need_chars:
                break
            g = groups.get((doc_id, order[j]))
            if not g:
                continue
            for row in g:
                t = row.get("text", "")
                if not t:
                    continue
                out.append(t)
                collected += len(t)
                if collected >= need_chars:
                    break
    return out


def _build_expanded_parts(
    cand: dict,
    max_chars: int,
    exp_index: dict,
) -> tuple:
    """Return (left_text, center_text, right_text).
    left/right are each at most max_chars characters, based on actual text length."""
    chunk_id = cand.get("chunk_id", "")
    c2p = exp_index["c2p"]
    groups = exp_index["groups"]
    doc_order = exp_index.get("doc_item_order", {})

    center_text = cand.get("text", "")
    if chunk_id not in c2p or max_chars <= 0:
        return ("", center_text, "")

    key, pos = c2p[chunk_id]
    doc_id, item_id = key
    group = groups[key]
    center_text = group[pos].get("text", "")

    # ── Left: previous chunks within the same item (by actual character count) ──
    left_parts: List[str] = []
    left_chars = 0
    for i in range(pos - 1, -1, -1):
        if left_chars >= max_chars:
            break
        t = group[i].get("text", "")
        if not t:
            continue
        left_parts.insert(0, t)
        left_chars += len(t)
    if left_chars < max_chars and doc_id:
        extra = _gather_adjacent_item_texts(
            doc_id, item_id, max_chars - left_chars,
            groups, doc_order, "prev")
        left_parts = extra + left_parts
    left_text = "\n".join(left_parts)
    if len(left_text) > max_chars:
        left_text = left_text[-max_chars:]

    # ── Right: next chunks within the same item (by actual character count) ──
    right_parts: List[str] = []
    right_chars = 0
    for i in range(pos + 1, len(group)):
        if right_chars >= max_chars:
            break
        t = group[i].get("text", "")
        if not t:
            continue
        right_parts.append(t)
        right_chars += len(t)
    if right_chars < max_chars and doc_id:
        extra = _gather_adjacent_item_texts(
            doc_id, item_id, max_chars - right_chars,
            groups, doc_order, "next")
        right_parts.extend(extra)
    right_text = "\n".join(right_parts)
    if len(right_text) > max_chars:
        right_text = right_text[:max_chars]

    return (left_text, center_text, right_text)


def expand_cand_text(cand: dict, expansion_chars: int, exp_index: dict) -> str:
    """Return the chunk text expanded by expansion_chars characters on each side.
    Result = left(≤expansion_chars) + center + right(≤expansion_chars)."""
    left, center, right = _build_expanded_parts(cand, expansion_chars, exp_index)
    parts = [p for p in [left, center, right] if p]
    return "\n".join(parts)


def eval_metrics_expanded(qrow: dict, cands_slice: list,
                          expansion_chars: int, exp_index: dict) -> dict:
    """Single expansion size; shorthand for eval_expansion_full."""
    r = eval_expansion_full(qrow, cands_slice, [max(len(cands_slice), 1)],
                            [expansion_chars], exp_index)
    k = max(len(cands_slice), 1)
    return r.get((k, expansion_chars), {})


def eval_metrics_expanded_batch(
    qrow: dict,
    cands_slice: list,
    expansion_sizes: List[int],
    exp_index: dict,
    _parts_cache: Optional[dict] = None,
) -> dict:
    """Evaluate several expansion sizes at once; delegates to eval_expansion_full."""
    k = len(cands_slice)
    r = eval_expansion_full(qrow, cands_slice, [k], expansion_sizes,
                            exp_index, _parts_cache=_parts_cache)
    return {size: r[(k, size)] for size in expansion_sizes if (k, size) in r}


def eval_expansion_full(
    qrow: dict,
    all_cands: list,
    k_list: list,
    expansion_sizes: List[int],
    exp_index: dict,
    _parts_cache: Optional[dict] = None,
) -> dict:
    """Evaluate all K × expansion_size combinations at once.

    The matching policy is identical to ctx_expansion=0: ``eval_metrics_for_slice`` is called as is.
    For each (K, size) pair, a temporary candidate list is passed in which only each candidate's
    ``text`` is replaced by its size-expanded string.

    Returns: ``{(k, size): metrics_dict}``
    """
    must_include = qrow.get("must_include") or []
    K_MAX = max(int(k) for k in k_list)
    max_exp = max(expansion_sizes)
    cands = all_cands[:K_MAX]

    # 1) parts per candidate (cached). _build_expanded_parts returns (left, center, right).
    parts_all = []
    for c in cands:
        cid = c.get("chunk_id", "")
        if _parts_cache is not None and cid in _parts_cache:
            parts_all.append(_parts_cache[cid])
        else:
            parts = _build_expanded_parts(c, max_exp, exp_index)
            parts_all.append(parts)
            if _parts_cache is not None and cid:
                _parts_cache[cid] = parts

    # 2) per-candidate per-size: expanded raw text. eval_metrics_for_slice only looks at text/doc_id.
    cand_text: list = []
    for left, center, right in parts_all:
        size_map = {}
        for size in expansion_sizes:
            l = left[-size:] if len(left) > size else left
            r = right[:size] if len(right) > size else right
            size_map[size] = "\n".join(p for p in [l, center, r] if p)
        cand_text.append(size_map)

    sorted_sizes = sorted(expansion_sizes)

    results: dict = {}
    for k in k_list:
        k_int = int(k)
        n = min(k_int, len(cands))

        # Text grows monotonically with size, so once everything hits the result can be copied forward
        prev_all_match = False
        prev_result = None
        for size in sorted_sizes:
            if prev_all_match:
                results[(k_int, size)] = prev_result
                continue

            # Temporary dicts with only the text swapped for the expanded version (input to eval_metrics_for_slice)
            expanded_cands = [
                {"text": cand_text[i][size], "doc_id": cands[i].get("doc_id", "")}
                for i in range(n)
            ]
            result = eval_metrics_for_slice(qrow, expanded_cands)
            results[(k_int, size)] = result
            if must_include and float(result.get("must_include_hit_ratio", 0.0)) >= 0.999:
                prev_all_match = True
                prev_result = result
    return results
