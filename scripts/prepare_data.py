"""Rebuild the filing folders used by the paper from the released structured corpus and SEC EDGAR.

The structured corpus (SDC source) is the Lucy SEC 10-K Structured Corpus
(https://doi.org/10.57967/hf/12538, archive Lucy-SEC-10K-Structured-Corpus.zip). This script

  1. flatten  : copies each filing of the extracted archive (downloads/<accession>/acceptance_datetime=<ts>/)
                to data/2016-2025 Nasdaq 100 10-K/<accession>/. The 36 legacy-layout duplicates stored directly
                under downloads/<accession>/ are not used.
  2. download : fetches the primary 10-K document of every filing from SEC EDGAR (metadata.json
                -> primary_document_url) and saves it as origin.htm. SEC requires a User-Agent that identifies
                you: pass --user-agent "Name email@example.com" or set SEC_USER_AGENT.
  3. clean    : converts origin.htm to cleaned_text.txt (tables to pipe-separated rows, Inline XBRL tags
                unwrapped, hidden text removed) with BeautifulSoup and Python's html.parser.
                cleaned_text.txt is the source of the flat corpus (CFT).

The chunked corpora (CFT: cleaned_full, SDC: contents_all) are then built by the retrieval code on first use
and cached in SEC10K_CACHE_DIR.

    python scripts/prepare_data.py all --archive-dir /path/to/extracted --user-agent "Name email@example.com"
    python scripts/prepare_data.py clean            # only step 3, on existing origin.htm files
"""
import argparse
import os
import re
import shutil
import sys
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import FILINGS_DIR  # noqa: E402


# ---------------------------------------------------------------- 1. flatten
def flatten(archive_dir: Path, out_dir: Path) -> None:
    root = archive_dir / "downloads" if (archive_dir / "downloads").is_dir() else archive_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for acc in sorted(p for p in root.iterdir() if p.is_dir()):
        subs = sorted(d for d in acc.iterdir() if d.is_dir() and d.name.startswith("acceptance_datetime="))
        if not subs:
            continue
        if len(subs) > 1:
            print(f"warning: {acc.name} has {len(subs)} acceptance folders, using {subs[-1].name}")
        dst = out_dir / acc.name
        dst.mkdir(exist_ok=True)
        for item in subs[-1].iterdir():
            target = dst / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
        n += 1
    print(f"flatten: {n} filings -> {out_dir}")


# ---------------------------------------------------------------- 2. download
def download(out_dir: Path, user_agent: str, sleep: float = 0.15) -> None:
    import json

    import requests

    if not user_agent:
        sys.exit("SEC EDGAR requires a User-Agent: pass --user-agent 'Name email@example.com' or set SEC_USER_AGENT")
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate", "Host": "www.sec.gov"}
    ok = skip = fail = 0
    for meta in sorted(out_dir.glob("*/metadata.json")):
        dst = meta.parent / "origin.htm"
        if dst.exists():
            skip += 1
            continue
        url = json.loads(meta.read_text(encoding="utf-8")).get("primary_document_url")
        if not url:
            fail += 1
            print(f"no primary_document_url: {meta.parent.name}")
            continue
        try:
            r = requests.get(url, headers=headers, timeout=30)
        except requests.RequestException as e:
            fail += 1
            print(f"error {meta.parent.name}: {e}")
            continue
        if r.status_code == 200:
            dst.write_text(r.text, encoding="utf-8")
            ok += 1
        else:
            fail += 1
            print(f"HTTP {r.status_code}: {meta.parent.name}")
        time.sleep(sleep)
    print(f"download: {ok} saved, {skip} already present, {fail} failed")


# ---------------------------------------------------------------- 3. clean
def process_tables_to_markdown(soup):
    """Replace every <table> by its rows as '| cell | cell |' lines."""
    for table in soup.find_all("table"):
        if table.get("style") and "display:none" in table.get("style").lower():
            table.decompose()
            continue
        rows = []
        for tr in table.find_all("tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            if any(cells):
                rows.append(f"| {' | '.join(cells)} |")
        if rows:
            new_tag = soup.new_tag("div")
            new_tag.string = "\n\n" + "\n".join(rows) + "\n\n"
            table.replace_with(new_tag)
    return soup


def clean_sec_html(raw_html: str) -> str:
    from bs4 import BeautifulSoup

    if not raw_html:
        return ""
    # Python's built-in parser, as used for the released corpora; lxml parses SEC-wrapped documents differently.
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "head", "meta", "link", "noscript", "xml", "ix:header", "ix:hidden"]):
        tag.decompose()
    for tag in soup.find_all(attrs={"style": re.compile(r"display\s*:\s*none", re.IGNORECASE)}):
        tag.decompose()
    for tag in soup.find_all(re.compile("^ix:")):
        tag.unwrap()
    soup = process_tables_to_markdown(soup)
    return soup.get_text(separator="\n\n", strip=True)


def clean_text_advanced(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"http://fasb\.org\S+", "", text)
    text = re.sub(r"xbrl[a-z]*:\S+", "", text)
    text = re.sub(r"\n\s*\d+\s*\n", "\n", text)                 # page numbers on their own line
    text = re.sub(r"([a-z])\n+\s*([a-z])", r"\1\2", text)       # words split across lines
    text = re.sub(r"([a-zA-Z])\n+\s*([A-Z]{2,})", r"\1\2", text)
    text = re.sub(r"[☑☐☒]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_one(html_path: str) -> str:
    p = Path(html_path)
    raw = p.read_text(encoding="utf-8")
    (p.parent / "cleaned_text.txt").write_text(clean_text_advanced(clean_sec_html(raw)), encoding="utf-8")
    return p.parent.name


def clean(out_dir: Path, workers: int) -> None:
    files = sorted(str(p) for p in out_dir.glob("*/origin.htm"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(_clean_one, files, chunksize=4):
            pass
    print(f"clean: {len(files)} filings -> cleaned_text.txt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["flatten", "download", "clean", "all"])
    ap.add_argument("--archive-dir", type=Path, help="extracted Lucy-SEC-10K-Structured-Corpus.zip (flatten, all)")
    ap.add_argument("--out-dir", type=Path, default=FILINGS_DIR, help=f"filing folders (default {FILINGS_DIR})")
    ap.add_argument("--user-agent", default=os.environ.get("SEC_USER_AGENT", ""))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    if a.step in ("flatten", "all"):
        if not a.archive_dir:
            ap.error("--archive-dir is required for flatten")
        flatten(a.archive_dir, a.out_dir)
    if a.step in ("download", "all"):
        download(a.out_dir, a.user_agent)
    if a.step in ("clean", "all"):
        clean(a.out_dir, a.workers)


if __name__ == "__main__":
    main()
