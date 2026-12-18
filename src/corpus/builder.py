"""Corpus building: contents_allowed, contents_all, cleaned_full, summaries_kp."""
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import config
from ..utils import read_json, read_jsonl, sha1_str, sliding_chunks, write_json


def _item_sort_key(item_id: str) -> tuple:
    """Sort key that orders item_1, item_1a, item_10, ... in SEC 10-K order.
    Maps to a (number, suffix) tuple: item_1→(1,""), item_1a→(1,"a"), item_10→(10,"")."""
    m = re.match(r"item_(\d+)([a-z]*)", item_id.lower())
    if m:
        return (int(m.group(1)), m.group(2))
    return (999, item_id)


def _load_cik2info() -> Dict[str, dict]:
    raw = read_json(config.TICKER_MAP_PATH)
    out = {}
    for _, v in raw.items():
        cik = str(v.get("cik_str", ""))
        out[cik] = {"ticker": v.get("ticker"), "title": v.get("title")}
    return out


def _grid_from_cells(cells: List[dict]) -> Tuple[List[List[str]], int, int]:
    if not cells:
        return [], 0, 0
    max_row = max_col = 0
    for cell in cells:
        pos = cell.get("pos") or {}
        r, c = int(pos.get("row", 0)), int(pos.get("col", 0))
        rs, cs = int(cell.get("rowspan", 1) or 1), int(cell.get("colspan", 1) or 1)
        max_row = max(max_row, r + rs - 1)
        max_col = max(max_col, c + cs - 1)
    nrows, ncols = max_row + 1, max_col + 1
    grid = [["" for _ in range(ncols)] for __ in range(nrows)]
    for cell in cells:
        pos = cell.get("pos") or {}
        r, c = int(pos.get("row", 0)), int(pos.get("col", 0))
        v = cell.get("v", "") or ""
        v = "" if v is None else str(v)
        if 0 <= r < nrows and 0 <= c < ncols:
            grid[r][c] = v
    return grid, nrows, ncols


def _mk_md_row(vals: List[str]) -> str:
    vals = [(v or "").strip().replace("\n", " ") for v in vals]
    return "| " + " | ".join(vals) + " |"


def table_json_to_markdown(tbl: dict, max_rows: Optional[int] = None) -> str:
    headers = tbl.get("headers") or []
    rows = tbl.get("rows") or []
    header_cells = []
    for hr in headers:
        header_cells.extend(hr or [])
    hgrid, hnrows, hncols = _grid_from_cells(header_cells)
    row_cells = []
    for rr in rows:
        row_cells.extend(rr or [])
    rgrid, rnrows, rncols = _grid_from_cells(row_cells)
    ncols = max(hncols, rncols)
    if ncols <= 0:
        return ""
    header_row = None
    if hnrows > 0 and len(hgrid) >= hnrows:
        header_row = hgrid[hnrows - 1][:ncols]
        if not any((x or "").strip() for x in header_row) and hnrows >= 1:
            header_row = hgrid[0][:ncols]
    if header_row is None or not any((x or "").strip() for x in header_row):
        header_row = [f"col{c+1}" for c in range(ncols)]
    md_lines = [_mk_md_row(header_row), _mk_md_row(["---"] * ncols)]
    kept = 0
    for r in range(rnrows):
        vals = []
        for c in range(ncols):
            v = (rgrid[r][c] if r < len(rgrid) and c < len(rgrid[r]) else "") or ""
            vals.append((v or "").strip())
        if not any(vals):
            continue
        md_lines.append(_mk_md_row(vals))
        kept += 1
        if max_rows is not None and kept >= max_rows:
            break
    if len(md_lines) <= 2:
        return ""
    return "\n".join(md_lines)


def _stringify_reference_block(x: dict) -> str:
    t = (x.get("type") or "").strip()
    title = (x.get("title") or "").strip()
    anchor = (x.get("anchor_text") or "").strip()
    target = (x.get("target") or "").strip()
    form = (x.get("form") or "").strip()
    parts = []
    if title:
        parts.append(title)
    if anchor:
        parts.append(anchor)
    if target:
        parts.append(f"Referenced target: {target}")
    if form:
        parts.append(f"Referenced form: {form}")
    if parts:
        return f"[{t}] " + "\n".join(parts)
    return ""


def stringify_contents_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        if ("headers" in val) or ("rows" in val):
            md = table_json_to_markdown(val, max_rows=None)
            return md if md.strip() else json.dumps(val, ensure_ascii=False)
        if "type" in val and "value" in val:
            t, v = val.get("type"), val.get("value")
            if t == "text":
                return str(v or "")
            if t == "table":
                return table_json_to_markdown(v, max_rows=None) if isinstance(v, dict) else str(v or "")
            if t in ("external_reference", "internal_reference"):
                return _stringify_reference_block(val)
            return stringify_contents_value(v)
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, list):
        parts = []
        for x in val:
            if isinstance(x, dict):
                t = (x.get("type") or "").strip()
                if t == "text":
                    parts.append(str(x.get("value") or ""))
                elif t == "table":
                    v = x.get("value")
                    parts.append(table_json_to_markdown(v, max_rows=None) if isinstance(v, dict) else str(v or ""))
                elif t in ("external_reference", "internal_reference"):
                    parts.append(_stringify_reference_block(x))
                else:
                    parts.append(stringify_contents_value(x.get("value")))
            else:
                parts.append(str(x))
        return "\n\n".join([p for p in parts if p and p.strip()])
    return str(val)


def extract_year_from_metadata(meta: dict) -> Optional[int]:
    s = meta.get("period_of_report_end_date") or meta.get("report_date") or (meta.get("path") or {}).get("date")
    if not s:
        return None
    m = re.search(r"(19|20)\d{2}", str(s))
    return int(m.group(0)) if m else None


def get_filing_company(meta: dict, cik2info: Dict[str, dict]) -> Tuple[str, str, str]:
    ciks = meta.get("ciks") or []
    filer = None
    for c in ciks:
        if "filer" in (c.get("roles") or []):
            filer = c
            break
    if filer is None and ciks:
        filer = ciks[0]
    cik = str((filer or {}).get("cik") or "")
    company = (filer or {}).get("name") or ""
    ticker = ""
    syms = (filer or {}).get("symbols") or []
    if syms:
        ticker = syms[0]
    if (not ticker) and cik in cik2info:
        ticker = cik2info[cik].get("ticker") or ""
    if (not company) and cik in cik2info:
        company = cik2info[cik].get("title") or ""
    return cik, company, ticker


def get_filing_ids(meta: dict) -> Tuple[str, str]:
    """Extract the filer's CIK/EIN from metadata.json."""
    ciks = meta.get("ciks") or []
    filer = None
    for c in ciks:
        if "filer" in (c.get("roles") or []):
            filer = c
            break
    if filer is None and ciks:
        filer = ciks[0]
    filer = filer or {}
    cik = str(filer.get("cik") or "")
    ein = str(filer.get("ein") or "")
    return cik, ein


def get_filing_meta_brief(meta: dict) -> Tuple[str, str, str]:
    """Three metadata fields for validity checks and traceability: form_type, acceptance_datetime, fiscal_year_end."""
    acceptance_datetime = str(meta.get("acceptance_datetime") or "")
    ciks = meta.get("ciks") or []
    filer = None
    for c in ciks:
        if "filer" in (c.get("roles") or []):
            filer = c
            break
    if filer is None and ciks:
        filer = ciks[0]
    filer = filer or {}
    fiscal_year_end = str(filer.get("fiscal_year_end") or "")
    form_type = ""
    filing_values = filer.get("filing_values") or []
    if isinstance(filing_values, list) and filing_values:
        fv0 = filing_values[0] if isinstance(filing_values[0], dict) else {}
        form_type = str(fv0.get("form_type") or "")
    return form_type, acceptance_datetime, fiscal_year_end


def read_summaries_item_summaries(summ_path: Path) -> dict:
    return read_json(summ_path).get("item_summaries") or {}


def build_item_filters_from_summaries(summ_path: Path) -> Tuple[set, set]:
    item_summaries = read_summaries_item_summaries(summ_path)
    allowed_kp = set()
    allowed_kp_or_summary = set()
    for item_id, obj in item_summaries.items():
        v = (obj or {}).get("value") or {}
        if not isinstance(v, dict):
            continue
        has_kp = v.get("key_points") is not None
        sm = v.get("summary")
        has_sum = bool((sm or "").strip()) if isinstance(sm, str) else (sm is not None)
        if has_kp:
            allowed_kp.add(item_id)
        if has_kp or has_sum:
            allowed_kp_or_summary.add(item_id)
    return allowed_kp, allowed_kp_or_summary


def _kp_appendix_for_item(item_summaries: dict, item_id: str) -> str:
    obj = (item_summaries or {}).get(item_id) or {}
    v = (obj.get("value") or {})
    if not isinstance(v, dict):
        return ""
    kp, sm = v.get("key_points"), v.get("summary")
    parts = []
    if isinstance(kp, dict) and kp:
        parts.append("[KEY_POINTS]")
        for k, txt in kp.items():
            if txt:
                parts.append(f"- {k}: {str(txt).strip()}")
    if sm:
        parts.append("[ITEM_SUMMARY]")
        parts.append(str(sm).strip())
    return "\n".join(parts).strip()


def build_corpus_contents(
    accession_dir: Path,
    mode: str,
    cik2info: Dict[str, dict],
    *,
    chunk_limit: int,
    chunk_overlap: int,
    max_chunks_per_filing: Optional[int],
) -> List[dict]:
    meta_path = accession_dir / "metadata.json"
    cont_path = accession_dir / "parsed" / "contents.json"
    summ_path = accession_dir / "refined" / "summaries.json"
    if not (meta_path.exists() and cont_path.exists()):
        return []
    meta = read_json(meta_path)
    year = extract_year_from_metadata(meta)
    cik, company, ticker = get_filing_company(meta, cik2info)
    _, ein = get_filing_ids(meta)
    form_type, acceptance_datetime, fiscal_year_end = get_filing_meta_brief(meta)
    allowed_kp = set()
    allowed_kp_or_summary = set()
    item_summaries = {}
    if summ_path.exists():
        item_summaries = read_summaries_item_summaries(summ_path)
        allowed_kp, allowed_kp_or_summary = build_item_filters_from_summaries(summ_path)
    if mode == "allowed":
        allowed_items = allowed_kp
        if not allowed_items:
            return []
        append_kp = False
    elif mode == "kp_or_summary":
        allowed_items = allowed_kp_or_summary
        if not allowed_items:
            return []
        append_kp = False
    elif mode == "all":
        allowed_items = None
        append_kp = False
    else:
        raise ValueError("mode must be one of: allowed|kp_or_summary|all")
    cont = read_json(cont_path)
    contents = cont.get("contents") or {}
    rows = []
    for item_id in sorted(contents.keys(), key=_item_sort_key):
        item_obj = contents[item_id]
        if allowed_items is not None and item_id not in allowed_items:
            continue
        title = (item_obj or {}).get("title") or item_id
        blocks = (item_obj or {}).get("value") or []
        text = f"{title}\n\n" + stringify_contents_value(blocks)
        if append_kp:
            appendix = _kp_appendix_for_item(item_summaries, item_id)
            if appendix:
                text = text.strip() + "\n\n" + appendix
        chunks = sliding_chunks(text, chunk_limit, chunk_overlap)
        if max_chunks_per_filing is not None:
            chunks = chunks[: max_chunks_per_filing]
        for i, ch in enumerate(chunks):
            rows.append({
                "accession": accession_dir.name,
                "doc_id": accession_dir.name,
                "cik": cik,
                "ein": ein,
                "form_type": form_type,
                "acceptance_datetime": acceptance_datetime,
                "fiscal_year_end": fiscal_year_end,
                "company": company,
                "ticker": ticker,
                "year": year,
                "source": f"contents_{mode}",
                "item_id": item_id,
                "chunk_id": f"{accession_dir.name}::contents_{mode}::{item_id}::{i:04d}",
                "text": ch,
            })
    return rows


def build_corpus_cleaned(
    accession_dir: Path,
    *,
    chunk_limit: int,
    chunk_overlap: int,
    max_chunks_per_filing: Optional[int],
) -> List[dict]:
    meta_path = accession_dir / "metadata.json"
    txt_path = accession_dir / "cleaned_text.txt"
    if not (meta_path.exists() and txt_path.exists()):
        return []
    meta = read_json(meta_path)
    year = extract_year_from_metadata(meta)
    cik, company, ticker = get_filing_company(meta, _load_cik2info())
    _, ein = get_filing_ids(meta)
    form_type, acceptance_datetime, fiscal_year_end = get_filing_meta_brief(meta)
    text = txt_path.read_text(encoding="utf-8", errors="ignore")
    chunks = sliding_chunks(text, chunk_limit, chunk_overlap)
    if max_chunks_per_filing is not None:
        chunks = chunks[: max_chunks_per_filing]
    rows = []
    for i, ch in enumerate(chunks):
        rows.append({
            "accession": accession_dir.name,
            "doc_id": accession_dir.name,
            "cik": cik,
            "ein": ein,
            "form_type": form_type,
            "acceptance_datetime": acceptance_datetime,
            "fiscal_year_end": fiscal_year_end,
            "company": company,
            "ticker": ticker,
            "year": year,
            "source": "cleaned",
            "item_id": None,
            "chunk_id": f"{accession_dir.name}::cleaned::{i:04d}",
            "text": ch,
        })
    return rows


def build_corpus_summaries_keypoints(
    accession_dir: Path,
    cik2info: Dict[str, dict],
    *,
    chunk_limit: int,
    chunk_overlap: int,
    max_chunks_per_filing: Optional[int],
) -> List[dict]:
    meta_path = accession_dir / "metadata.json"
    summ_path = accession_dir / "refined" / "summaries.json"
    if not (meta_path.exists() and summ_path.exists()):
        return []
    meta = read_json(meta_path)
    year = extract_year_from_metadata(meta)
    cik, company, ticker = get_filing_company(meta, cik2info)
    _, ein = get_filing_ids(meta)
    form_type, acceptance_datetime, fiscal_year_end = get_filing_meta_brief(meta)
    header_info = []
    if ticker:
        header_info.append(f"[{ticker}]")
    if company:
        header_info.append(company)
    if year:
        header_info.append(f"({year})")
    header_str = " ".join(header_info) if header_info else ""
    item_summaries = read_summaries_item_summaries(summ_path)
    rows = []
    for item_id in sorted(item_summaries.keys(), key=_item_sort_key):
        obj = item_summaries[item_id]
        v = (obj or {}).get("value") or {}
        has_kp = v.get("key_points") is not None
        has_sm = v.get("summary") is not None
        if not (has_kp or has_sm):
            continue
        kp = v.get("key_points") or {}
        sm = v.get("summary")
        item_header = f"{header_str} - Item: {item_id}" if header_str else f"Item: {item_id}"
        base_meta = {
            "accession": accession_dir.name,
            "doc_id": accession_dir.name,
            "cik": cik,
            "ein": ein,
            "form_type": form_type,
            "acceptance_datetime": acceptance_datetime,
            "fiscal_year_end": fiscal_year_end,
            "company": company,
            "ticker": ticker,
            "year": year,
            "source": "summaries_kp",
            "item_id": item_id,
        }
        chunk_idx = 0
        # 1) One overall summary -> one row
        if sm:
            text = f"{item_header}\nSummary: {str(sm).strip()}"
            rows.append({
                **base_meta,
                "chunk_id": f"{accession_dir.name}::summaries_kp::{item_id}::summary::{chunk_idx:04d}",
                "text": text,
            })
            chunk_idx += 1
        # 2) One summary per key -> one row per key
        if isinstance(kp, dict) and kp:
            for k, txt in kp.items():
                if not txt:
                    continue
                text = f"{item_header}\n- {k}: {str(txt).strip()}"
                rows.append({
                    **base_meta,
                    "chunk_id": f"{accession_dir.name}::summaries_kp::{item_id}::kp_{k}::{chunk_idx:04d}",
                    "text": text,
                })
                chunk_idx += 1
                if max_chunks_per_filing is not None and chunk_idx >= max_chunks_per_filing:
                    break
    return rows


def _collect_xbrl_facts_from_raw(raw: Any) -> List[dict]:
    """
    xbrl.json layout: root.facts (object).statements (array) → each statement.facts (array) holds the facts.
    Returns root.facts.statements[].facts flattened.
    """
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, dict):
        return []
    facts_obj = raw.get("facts")
    if not isinstance(facts_obj, dict):
        return []
    statements = facts_obj.get("statements")
    if not isinstance(statements, list):
        return []
    out: List[dict] = []
    for st in statements:
        if not isinstance(st, dict):
            continue
        sub = st.get("facts")
        if isinstance(sub, list):
            out.extend(sub)
    return out


def _load_xbrl_facts(parsed_dir: Path) -> List[dict]:
    """Load XBRL facts from xbrl.json, xbrl_all.json, or xbrl_facts.ndjson."""
    facts: List[dict] = []
    # 1) xbrl.json
    xbrl_json = parsed_dir / "xbrl.json"
    if xbrl_json.exists():
        try:
            raw = read_json(xbrl_json)
            facts = _collect_xbrl_facts_from_raw(raw)
        except Exception:
            pass
    # 2) xbrl_all.json (same layout assumed)
    if not facts:
        xbrl_all = parsed_dir / "xbrl_all.json"
        if xbrl_all.exists():
            try:
                raw = read_json(xbrl_all)
                facts = _collect_xbrl_facts_from_raw(raw)
            except Exception:
                pass
    # 3) xbrl_facts.ndjson (one fact per line)
    if not facts:
        ndjson_path = parsed_dir / "xbrl_facts.ndjson"
        if ndjson_path.exists():
            try:
                facts = read_jsonl(ndjson_path)
            except Exception:
                pass
    return facts if isinstance(facts, list) else []


def build_corpus_xbrl(accession_dir: Path) -> List[dict]:
    """Build one row per XBRL fact. Embedding text: concept/label (metric) + period + value & unit (result)."""
    parsed_dir = accession_dir / "parsed"
    if not parsed_dir.exists():
        return []
    facts = _load_xbrl_facts(parsed_dir)
    if not facts:
        return []
    rows = []
    accession = accession_dir.name
    for idx, fact in enumerate(facts):
        if not isinstance(fact, dict):
            continue
        qualified_concept = (fact.get("qualified_concept") or "").strip()
        concept = (fact.get("concept") or "").strip()
        label = (fact.get("label") or "").strip() or concept or qualified_concept
        period = fact.get("period") or {}
        start = (period.get("start") or period.get("startDate") or "").strip()
        end = (period.get("end") or period.get("endDate") or "").strip()
        value = fact.get("value")
        unit = (fact.get("unit") or "").strip()
        context_ref = (fact.get("context_ref") or "").strip()
        source_ref = (fact.get("source") or "").strip()  # location in the source filing, e.g. "0001594805-25-000012:f-1182"
        # Embedding text: which metric (concept/label) + period + amount and unit (value & unit)
        text_parts = [
            "Concept:",
            qualified_concept or concept or "—",
            "Label:",
            label,
            "Period:",
            start or "—",
            "to",
            end or "—",
            "Value:",
            value if value is not None else "—",
            unit or "",
        ]
        text = " ".join(str(p).strip() for p in text_parts if str(p).strip())
        chunk_id = f"{accession}::xbrl::{concept or qualified_concept}::{context_ref}::{idx}"
        rows.append({
            "doc_id": accession,
            "chunk_id": chunk_id,
            "text": text,
            "source": "xbrl",
            "source_ref": source_ref,  # points back to the source table/data for XBRL hits
            "concept": concept or qualified_concept,
            "context_ref": context_ref,
        })
    return rows


def build_or_load_corpus(corpus_name: str) -> List[dict]:
    # Cache key covers the full data set (not truncated by accession count). It uses the name of the filings folder,
    # not its absolute path, so the corpus file names are the same on every machine.
    cfg = {
        "root": config.ROOT_DIR.name,
        "corpus": corpus_name,
        "chunk_limit": config.CHUNK_CHAR_LIMIT,
        "chunk_overlap": config.CHUNK_CHAR_OVERLAP,
        "embed_model": str(config.EMBED_MODEL_NAME_OR_PATH),
        "embed_max_length": int(config.EMBED_MAX_LENGTH),
        "batch_max_chunks_per_filing": (
            int(config.BATCH_MAX_CHUNKS_PER_FILING) if config.BATCH_MAX_CHUNKS_PER_FILING is not None else None
        ),
    }
    if corpus_name == "xbrl":
        cfg["xbrl_schema"] = "v2"  # parsing of concept/label/period/value/unit for embedding
    cache_key = sha1_str(json.dumps(cfg, sort_keys=True))
    cache_path = config.CACHE_DIR / f"corpus_{corpus_name}_{cache_key}.jsonl"
    if cache_path.exists():
        rows = read_jsonl(cache_path)
        print(f"[cache] loaded corpus {corpus_name}: rows={len(rows)} -> {cache_path.name}")
        return rows
    cik2info = _load_cik2info()
    accession_dirs = sorted(
        [p for p in config.ROOT_DIR.iterdir() if p.is_dir() and (p / "metadata.json").exists()],
        key=lambda p: p.name,
    )
    rows_all = []
    
    for acc_dir in accession_dirs:
        if corpus_name == "contents_allowed":
            rows = build_corpus_contents(
                acc_dir, "allowed", cik2info,
                chunk_limit=config.CHUNK_CHAR_LIMIT,
                chunk_overlap=config.CHUNK_CHAR_OVERLAP,
                max_chunks_per_filing=config.BATCH_MAX_CHUNKS_PER_FILING,
            )
        elif corpus_name == "contents_all":
            rows = build_corpus_contents(
                acc_dir, "all", cik2info,
                chunk_limit=config.CHUNK_CHAR_LIMIT,
                chunk_overlap=config.CHUNK_CHAR_OVERLAP,
                max_chunks_per_filing=config.BATCH_MAX_CHUNKS_PER_FILING,
            )
        elif corpus_name == "cleaned_full":
            rows = build_corpus_cleaned(
                acc_dir,
                chunk_limit=config.CHUNK_CHAR_LIMIT,
                chunk_overlap=config.CHUNK_CHAR_OVERLAP,
                max_chunks_per_filing=config.BATCH_MAX_CHUNKS_PER_FILING,
            )
        elif corpus_name == "summaries_kp":
            rows = build_corpus_summaries_keypoints(
                acc_dir, cik2info,
                chunk_limit=config.CHUNK_CHAR_LIMIT,
                chunk_overlap=config.CHUNK_CHAR_OVERLAP,
                max_chunks_per_filing=config.BATCH_MAX_CHUNKS_PER_FILING,
            )
        elif corpus_name == "xbrl":
            rows = build_corpus_xbrl(acc_dir)
        else:
            raise ValueError("unknown corpus_name")
        if rows:
            rows_all.extend(rows)
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        for r in rows_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[cache] saved corpus {corpus_name}: rows={len(rows_all)} -> {cache_path.name}")
    return rows_all
