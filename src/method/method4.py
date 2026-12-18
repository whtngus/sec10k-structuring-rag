"""Method 4: LLM-based (company) extraction → filtered document search.

Flow:
1. Dense search over the summary corpus → top-N chunks
2. Collect the unique company candidates from the top-N
3. Pass the query + candidate list to the LLM → it selects the target company
4. The LLM also extracts the year from the question; filter by (company, year)
"""
import json
import os
import re
import time
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import requests

from .base import apply_rerank, retrieve

# The google-genai SDK is needed only when M4_LLM_MODEL is a Gemini model → lazy import
_genai = None
_genai_types = None


def _lazy_genai():
    """Import google-genai only when needed; raise a clear error if it is not installed."""
    global _genai, _genai_types
    if _genai is None:
        try:
            from google import genai as _g
            from google.genai import types as _gt
        except Exception as e:
            raise RuntimeError(
                "M4_LLM_MODEL specifies a Gemini model, but google-genai is not installed. "
                "Run `pip install google-genai` and try again."
            ) from e
        _genai = _g
        _genai_types = _gt
    return _genai, _genai_types


_YEAR_RE = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")
_GENERIC_COMPANY_TOKENS = {
    "inc",
    "corp",
    "ltd",
    "company",
    "corporation",
    "holdings",
    "group",
    "co",
    "l.p.",
    "lp",
}


def _norm_year(v: Any) -> Optional[int]:
    """Parse a year from int or str; only 1900-2099 is considered valid."""
    if v is None:
        return None
    if isinstance(v, int):
        y = v
    elif isinstance(v, str):
        s = v.strip().replace(",", "")
        if not s:
            return None
        m = re.search(r"(19\d{2}|20\d{2})", s)
        if not m:
            return None
        y = int(m.group(1))
    else:
        s = str(v).strip()
        m = re.search(r"(19\d{2}|20\d{2})", s)
        if not m:
            return None
        y = int(m.group(1))

    if 1900 <= y <= 2099:
        return y
    return None


def _extract_year_spans(query: str) -> List[Tuple[int, int]]:
    """Extract the years mentioned in the query as (year, start_idx)."""
    if not query:
        return []
    out: List[Tuple[int, int]] = []
    for m in _YEAR_RE.finditer(query):
        try:
            y = int(m.group(1))
        except Exception:
            continue
        if 1900 <= y <= 2099:
            out.append((y, m.start(1)))
    return out


def _company_token_earliest_pos(query_lc: str, company: str) -> Optional[int]:
    """Tokenize the company string and return the earliest position of any token in the query."""
    if not query_lc or not company:
        return None
    tokens = [t for t in re.split(r"[^a-z0-9]+", company.lower()) if len(t) >= 3]
    tokens = [t for t in tokens if t not in _GENERIC_COMPANY_TOKENS]
    if not tokens:
        return None
    best = None
    for tok in tokens:
        pos = query_lc.find(tok)
        if pos < 0:
            continue
        if best is None or pos < best:
            best = pos
    return best


def _choose_year_for_company(
    query: str, company: str, year_spans: List[Tuple[int, int]]
) -> Optional[int]:
    """
    Prefer the year that appears closest to the company mention in the query.

    - If no company token is found in the query: take the first year in year_spans
    - Otherwise: take the year closest to the company mention
    """
    if not year_spans:
        return None
    if not query:
        return year_spans[0][0]

    query_lc = query.lower()
    mention_pos = _company_token_earliest_pos(query_lc, company)
    if mention_pos is None:
        return year_spans[0][0]

    # Pick the year whose start_idx is closest to mention_pos
    best_year: Optional[int] = None
    best_dist: Optional[int] = None
    for y, start in year_spans:
        dist = abs(start - mention_pos)
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_year = y
    return best_year


def _extract_company_year_candidates(
    s1_results: List[dict],
    corpus_summ_kp: List[dict],
    max_candidates: int = 100,
) -> list:
    """Extract (company/ticker/doc_id) candidates from the summary search results.

    Note: year is kept only as candidate metadata; it is not used for LLM selection or document filtering.
    """
    doc_meta = {}
    for row in corpus_summ_kp:
        did = row.get("doc_id", "")
        if did and did not in doc_meta:
            doc_meta[did] = {
                "company": row.get("company", ""),
                "ticker": row.get("ticker", ""),
                "year": row.get("year", ""),
            }
    seen = set()
    candidates = []
    for c in s1_results:
        did = c.get("doc_id", "")
        if not did or did in seen:
            continue
        seen.add(did)
        m = doc_meta.get(did, {})
        company = m.get("company", "")
        ticker = m.get("ticker", "")
        year = m.get("year", "")
        if company or ticker:
            candidates.append({
                "doc_id": did,
                "company": company,
                "ticker": ticker,
                "year": year,
            })
        if len(candidates) >= max_candidates:
            break
    return candidates


def _dedup_company_year(candidates: list) -> list:
    """Deduplicate candidates by company (year is blanked)."""
    seen = set()
    deduped = []
    for c in candidates:
        comp = c.get("company", "") or ""
        ticker = c.get("ticker", "") or ""
        k = _norm_company_key(comp)
        if not k:
            k = ticker.lower().strip()
        if not k or k in seen:
            continue
        seen.add(k)
        c2 = dict(c)
        c2["year"] = ""  # hide year in displays and logs
        deduped.append(c2)
    return deduped


def _norm_company_key(s: str) -> str:
    """Normalize a company name for comparison: lowercase, collapse whitespace, drop suffixes like /MD/."""
    if not s:
        return ""
    t = str(s).lower().strip()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s*/\s*[a-z]{1,4}\s*/\s*$", "", t)  # trailing /MD/ /DE/ ...
    t = re.sub(r"[,.\s]+$", "", t)
    return t


def _company_match(llm_company: str, c: dict) -> bool:
    """Whether the LLM's company string matches a candidate (lenient name match; ticker also accepted)."""
    a = _norm_company_key(llm_company)
    b = _norm_company_key(c.get("company", ""))
    tk = (c.get("ticker") or "").lower().strip()
    if not a:
        return False
    if a == b:
        return True
    if a in b or b in a:
        return True
    if tk and (a == tk or a in tk or tk in a):
        return True
    return False


def _find_candidate_for_llm_company(llm_company: str, unique_candidates: list) -> Optional[dict]:
    """Return the candidate matching the LLM's company string, if any."""
    for c in unique_candidates:
        if _company_match(llm_company, c):
            return c
    return None


def _build_llm_messages(query: str, unique_candidates: list) -> list:
    """Build chat messages in the instruction format of the routing LLM.

    To save tokens, candidates are shown by company only;
    the LLM extracts the year from the question and returns it alongside.
    """
    lines = [
        (c.get("company") or c.get("ticker") or "").strip()
        for c in unique_candidates
    ]
    lines = [x for x in lines if x]
    cands_str = "\n".join(lines)

    return [
        {
            "role": "user",
            "content": f"""You are given:
Q (user question):
{query}

Candidates (strings exactly as shown below; each candidate is a company name or ticker-like label):
{cands_str}

Task:
1) Choose ONE target candidate string that matches the company asked in Q.
2) Extract the filing/reporting year that Q is referring to.
   - If Q contains an explicit year (e.g., 2019, 2021), output that year as an integer.
   - If Q does not contain any explicit year, output null for the year.
3) If you cannot match any candidate company to Q, output an empty JSON array [].

Hard output rules:
- Output JSON ONLY. No markdown, no backticks, no explanations.
- Output format must be exactly one of:
  a) [[\"<candidate_string>\", <year_or_null>]]
  b) []
- <candidate_string> must be EXACTLY one line from the Candidates list (verbatim match, same casing/spelling as shown).
- <year_or_null> must be either an integer (e.g., 2020) or null (not \"null\").
- If there are multiple years in Q, choose the year most likely referenced by the question (prefer the one closest to the company mention / the most specific reporting year).

Output examples:
- Q: "What was ABC in 2021?" Candidates: ABC -> [["ABC", 2021]]
- Q: "What was ABC?" Candidates: ABC -> [["ABC", null]]
- Q: "Something about ZZZ" Candidates: ABC, DEF -> []
""",
        }
    ]


def _call_llm_sllm(messages: list, llm_url: str, temperature: float, timeout: int) -> str:
    """Call a local sLLM server (OpenAI-compatible endpoint such as vLLM / TGI)."""
    resp = requests.post(
        llm_url,
        json={
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 100,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _messages_to_gemini_prompt(messages: list) -> str:
    """Join OpenAI-style messages into a single Gemini prompt string.

    _build_llm_messages produces a single user turn, so its content is used as is
    (system and user turns are both handled safely).
    """
    parts = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if not content:
            continue
        if role == "system":
            parts.append(f"[SYSTEM]\n{content}")
        else:
            parts.append(content)
    return "\n\n".join(parts).strip()


def _call_llm_gemini(
    messages: list,
    model: str,
    temperature: float,
    timeout: int,
    max_retries: int = 5,
) -> str:
    """Call the Gemini API (google-genai SDK); this is not an OpenAI-compatible interface."""
    genai, gtypes = _lazy_genai()

    # config injects GEMINI_API_KEY into os.environ, so Client() alone also picks it up
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    client = genai.Client(api_key=api_key) if api_key else genai.Client()

    prompt = _messages_to_gemini_prompt(messages)
    cfg = gtypes.GenerateContentConfig(
        temperature=float(temperature),
        max_output_tokens=128,
        response_mime_type="application/json",  # request JSON-only output
    )

    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=cfg,
            )
            text = getattr(resp, "text", None)
            if not text:
                # Extract directly from the response structure (candidates[0].content.parts[0].text)
                try:
                    cand = resp.candidates[0]
                    text = "".join(
                        getattr(p, "text", "") for p in cand.content.parts
                    ).strip()
                except Exception:
                    text = ""
            return (text or "").strip()
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            transient = any(
                k in msg
                for k in (
                    "rate",
                    "quota",
                    "deadline",
                    "unavailable",
                    "503",
                    "429",
                    "timeout",
                    "temporarily",
                )
            )
            if transient and attempt < max_retries - 1:
                sleep_s = min(2 ** attempt, 20) + 0.1 * attempt
                time.sleep(sleep_s)
                continue
            raise
    raise RuntimeError(f"[gemini-m4] retry exhausted: {last_err!r}")


def _call_llm(
    messages: list,
    llm_url: str,
    temperature: float,
    timeout: int,
    llm_model: Optional[str] = None,
) -> str:
    """LLM call wrapper for Method 4.

    If llm_model is None or empty, call the local sLLM server (llm_url);
    otherwise call that model through the Gemini API (google-genai SDK).
    """
    if llm_model:
        return _call_llm_gemini(
            messages,
            model=llm_model,
            temperature=temperature,
            timeout=timeout,
        )
    return _call_llm_sllm(messages, llm_url, temperature, timeout)



def _parse_llm_response(response: str, unique_candidates: list) -> list:
    """Parse the LLM response and return the matched candidates.

    The LLM output is expected to be a JSON array only:
    [[\"company\", <year_or_null>]]

    - A company is included if it matches the candidate list
    - year is None if missing (null or unparsable)
    - Falls back to the top 3 candidates (year=None) when the response is empty, unparsable or unmatched
    """
    def _fallback() -> list:
        out = []
        for c in unique_candidates[:3]:
            comp = (c.get("company") or c.get("ticker") or "").strip()
            out.append({"company": comp, "ticker": c.get("ticker", "") or "", "year": None})
        return out

    if not response:
        return _fallback()

    t = response.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```$", "", t)

    # Extract the array
    m = re.search(r"\[.*\]", t, flags=re.DOTALL)
    if not m:
        return _fallback()
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return _fallback()
    if not isinstance(arr, list):
        return _fallback()

    # Empty array from the LLM (no candidate matches the question) → fall back to the top candidates
    if not arr:
        return _fallback()

    cand_lookup = {}
    for c in unique_candidates:
        comp = (c.get("company") or "").lower().strip()
        if comp:
            cand_lookup[comp] = c
        tk = (c.get("ticker") or "").lower().strip()
        if tk:
            cand_lookup[tk] = c

    matched = []
    seen = set()  # deduplicate by company only
    for item in arr:
        llm_company = ""
        llm_year = None

        if isinstance(item, list) and len(item) >= 1:
            # e.g. [\"AAPL\", 2020] or [\"AAPL\", null]
            llm_company = str(item[0]).strip()
            if len(item) >= 2:
                llm_year = _norm_year(item[1])
        elif isinstance(item, dict):
            # e.g. {\"company\": \"...\", \"year\": 2020} or {\"ticker\": \"...\", \"year\": null}
            llm_company = str(item.get("company") or item.get("ticker") or "").strip()
            llm_year = _norm_year(item.get("year"))
        else:
            continue

        if not llm_company:
            continue

        found = cand_lookup.get(llm_company.lower())
        if not found:
            found = _find_candidate_for_llm_company(llm_company, unique_candidates)
        if not found:
            # Exact key lookup failed: retry with the normalized company name
            for c in unique_candidates:
                if _company_match(llm_company, c):
                    found = c
                    break

        if not found:
            continue

        key = _norm_company_key(found.get("company", "") or llm_company)
        if not key or key in seen:
            continue
        seen.add(key)

        matched.append(
            {
                "company": found.get("company") or llm_company,
                "ticker": found.get("ticker", "") or "",
                "year": llm_year,
            }
        )

    return matched if matched else _fallback()


def retrieve_method4(
    query: str,
    *,
    embedder: Any,
    reranker: Any,
    corpus_summ_kp: List[dict],
    index_summ_kp: Any,
    resolve_target_corpus: Callable,
    top_summ_chunks: int = 100,
    target_corpus_name: str = "contents_allowed",
    topk: int = 10,
    use_rerank: bool = False,
    rerank_topn: int = 50,
    llm_url: str = "http://localhost:8000/v1/chat/completions",
    llm_temperature: float = 0.2,
    llm_timeout: int = 120,
    llm_model: Optional[str] = None,
    q_emb_vec: Optional[np.ndarray] = None,
    stage_info: Optional[dict] = None,
) -> List[dict]:
    """Method 4: LLM extracts company from query + candidates → search filtered corpus."""
    if q_emb_vec is not None:
        q_emb_1d = q_emb_vec.reshape(-1).astype(np.float32)
        q_emb_2d = q_emb_vec.reshape(1, -1).astype(np.float32)
    else:
        q_emb_2d = embedder.encode([query]).astype(np.float32)
        q_emb_1d = q_emb_2d.reshape(-1)

    # Stage 1: summary search
    s1 = retrieve(
        query,
        corpus_rows=corpus_summ_kp,
        faiss_index=index_summ_kp,
        embedder=embedder,
        reranker=reranker,
        topk=int(top_summ_chunks * 3),
        use_rerank=False,
        q_emb_vec=q_emb_2d,
    )

    # Stage 2: candidate extraction + deduplication
    candidates = _extract_company_year_candidates(s1, corpus_summ_kp, max_candidates=top_summ_chunks)
    unique_candidates = _dedup_company_year(candidates)

    if stage_info is not None:
        stage_info["s1_n_chunks"] = len(s1)
        stage_info["s1_unique_candidates"] = len(unique_candidates)
        stage_info["llm_candidates"] = [
            {"company": c["company"], "ticker": c["ticker"], "year": c.get("year", "")}
            for c in unique_candidates
        ]

    # Stage 3: LLM selects the company
    messages = _build_llm_messages(query, unique_candidates)
    if stage_info is not None:
        stage_info["llm_backend"] = "gemini" if llm_model else "sllm"
        stage_info["llm_model"] = llm_model or ""
    try:
        llm_response = _call_llm(
            messages, llm_url, llm_temperature, llm_timeout, llm_model=llm_model
        )
    except Exception as e:
        llm_response = ""
        if stage_info is not None:
            stage_info["llm_error"] = str(e)

    selected = _parse_llm_response(llm_response, unique_candidates)

    # Stage 4: search within the selected documents (filtered by the LLM's company/year)
    selected_doc_ids = set()
    stage_llm_selected_with_year = []
    for sel in selected:
        sel_company = sel.get("company") or sel.get("ticker") or ""
        chosen_year = _norm_year(sel.get("year"))

        stage_llm_selected_with_year.append(
            {
                "company": sel_company,
                "ticker": sel.get("ticker", "") or "",
                # None when no year was given
                "year": chosen_year,
            }
        )

        matched_cs = [c for c in candidates if _company_match(sel_company, c)]
        if not matched_cs:
            continue

        # No year: filter by company only
        if chosen_year is None:
            for c in matched_cs:
                selected_doc_ids.add(c["doc_id"])
            continue

        exact = [c for c in matched_cs if _norm_year(c.get("year")) == chosen_year]
        if exact:
            for c in exact:
                selected_doc_ids.add(c["doc_id"])
        else:
            # Year given but no document for that year: fall back to company only
            for c in matched_cs:
                selected_doc_ids.add(c["doc_id"])

    if stage_info is not None:
        stage_info["llm_response"] = llm_response
        stage_info["llm_selected"] = stage_llm_selected_with_year
    # If the LLM selection matched no candidate, search the full corpus instead of narrowing to arbitrary candidates (empty subset below)

    rows, embs, idx_full, doc2idx = resolve_target_corpus(target_corpus_name)
    subset_indices = []
    for did in selected_doc_ids:
        subset_indices.extend(doc2idx.get(did, []))

    if not subset_indices:
        return retrieve(
            query,
            corpus_rows=rows,
            faiss_index=idx_full,
            embedder=embedder,
            reranker=reranker,
            topk=topk,
            use_rerank=use_rerank,
            rerank_topn=rerank_topn,
            q_emb_vec=q_emb_2d,
        )

    subset_indices = np.asarray(subset_indices, dtype=np.int64)
    mat = np.asarray(embs[subset_indices], dtype=np.float32)
    scores = mat @ q_emb_1d
    n_candidates = max(topk, rerank_topn) if use_rerank else topk
    n_candidates = min(n_candidates, len(scores))
    order = np.argsort(-scores)[:n_candidates]
    top_indices = subset_indices[order]
    top_scores = scores[order]

    cands = []
    for rank, (i, sc) in enumerate(zip(top_indices, top_scores)):
        r = rows[int(i)]
        cands.append({
            "doc_id": r.get("doc_id"),
            "chunk_id": r.get("chunk_id"),
            "text": r.get("text"),
            "meta": r,
            "score_dense": float(sc),
        })

    if use_rerank and cands:
        cands = apply_rerank(query, cands, reranker)
    return cands[:topk]
