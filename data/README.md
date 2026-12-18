# Data

| What | Source |
|---|---|
| 913 filings: `metadata.json`, `parsed/` (SDC source), `refined/summaries.json` (summary index) | Lucy SEC 10-K Structured Corpus, https://doi.org/10.57967/hf/12538 (archive `Lucy-SEC-10K-Structured-Corpus.zip`) |
| `origin.htm` (raw primary 10-K document) and `cleaned_text.txt` (CFT source) | SEC EDGAR, via `scripts/prepare_data.py` |
| question sets, ticker map | this folder |

Rebuild the filing folders:

```bash
python scripts/prepare_data.py all --archive-dir /path/to/extracted --user-agent "Your Name you@example.com"
```

`flatten` copies `downloads/<accession>/acceptance_datetime=<ts>/` to `data/2016-2025 Nasdaq 100 10-K/<accession>/` (the 36
legacy-layout duplicates are not used), `download` saves each filing's `primary_document_url` as `origin.htm`, and `clean` writes
`cleaned_text.txt`. On the original files, `clean` reproduces the `cleaned_text.txt` used in the paper exactly.

Layout (default `SEC10K_DATA_DIR=data/`, `SEC10K_CACHE_DIR=cache/`):

```
data/
  2016-2025 Nasdaq 100 10-K/              913 filings, one folder per accession number (built by prepare_data.py)
  company_tickers.json                    SEC ticker -> CIK map (snapshot used in the paper)
  qa_validation_v3_moved_llm_check_hc/    sLLM question set: 1,230 audited records (level1-4); the first 200 per level
                                          (199 for L3) form the benchmark (798 after the exclusion in Note S5), the
                                          rest the held-out validation set (427 after removing four overlaps)
  qa_out_8_claude_check_hc/               LLM question set
paper/independent/
  independent_qa.jsonl                    separate raw-filing-grounded question set (120 questions)
  independent_candidates.jsonl            generated candidates before the LLM check
results/paper/                            per-question results of the reported experiments
cache/                                    built on first use
  corpus_cleaned_full_d34cb3b5003bfbf9b77af0b5ae0349bf5703b1fa.jsonl   CFT corpus (2,000-character chunks, 300 overlap)
  corpus_contents_all_ce6b99a16ebbd2f58f7b42c3eca905ff94b0ea9b.jsonl   SDC corpus (same chunking)
```

The list of filings is in `paper/ESM_2.csv`. All source filings are public on SEC EDGAR (https://www.sec.gov/search-filings).
