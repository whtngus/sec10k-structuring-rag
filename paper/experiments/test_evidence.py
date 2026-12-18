"""Unit tests for the evidence matcher (run: python -m pytest -q paper/experiments/test_evidence.py, or python paper/experiments/test_evidence.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import match, evidence_objects, normalize  # noqa: E402

# (anchor, text, expected)
CASES = [
    # known failure cases of plain substring matching
    ("12.6", "a margin of 126 basis points", False),
    ("12.6", "grew 112.65 percent", False),
    ("-1,200", "a gain of 1,200", False),
    ("10%", "10 million shares", False),
    ("1.2 billion", "revenue of $1,200 million", True),
    ("Revenue 2024", "Revenue 2023", False),
    # further boundary cases
    ("10", "in fiscal 2010", False),
    ("2024", "fiscal 2024 results", True),
    ("2024", "fiscal 20245", False),
    ("1,234", "a total of 11,234", False),
    ("1,234", "a total of 1,234.5", False),
    ("1,234", "a total of $1,234 thousand", True),
    ("$1,234", "1,234", True),
    ("1,234,567", "1234567", True),
    ("-1,200", "net loss (1,200)", True),
    ("-1,200", "net loss −1,200", True),
    ("1,200", "net loss (1,200)", True),          # unsigned anchor quotes the magnitude
    ("10%", "an increase of 10 %", True),
    ("10%", "an increase of 10.5%", False),
    ("10", "an increase of 10%", True),
    ("3.5 billion", "3,500 million", True),
    ("3.5 billion", "3.5 million", False),
    ("$4.2 billion", "4.2 billion", True),
    ("shares outstanding", "Shares Outstanding:", True),
    ("share repurchase", "share repurchases", True),
    ("O'Reilly", "O’Reilly Automotive", True),
    ("non-GAAP", "non GAAP measures", True),
    ("net revenue", "netrevenue", False),
    ("Item 7", "Item 7A", False),
    ("Item 7", "see Item 7.", True),
]


def test_cases():
    bad = [(a, t, e) for a, t, e in CASES if match(a, t) != e]
    assert not bad, bad


def test_no_cross_candidate_join():
    # an anchor split across two candidates is not matched when candidates are matched separately
    a, b = "total revenue was", "1,200 million"
    assert not match("total revenue was 1,200 million", a) and not match("total revenue was 1,200 million", b)


def test_evidence_objects_without_doc_fields():
    q = {"relevant_doc_ids": ["A", "B"], "must_include": ["7,000"], "contexts": {"DOC1": "x", "DOC2": "Revenue was 7,000."}}
    assert evidence_objects(q)[0] == [("B", "7,000")]


def test_evidence_objects_per_filing():
    q = {"relevant_doc_ids": ["A", "B"], "must_include": ["revenue", "5,000", "zzz"],
         "doc": {"accession": "A"}, "doc2": {"accession": "B"},
         "contexts": {"DOC1": "Revenue was 5,000.", "DOC2": "Revenue was 7,000."}}
    objs, gold = evidence_objects(q)
    assert set(objs) == {("A", "revenue"), ("B", "revenue"), ("A", "5,000"), (None, "zzz")}, objs


def test_l3_second_context_same_filing():
    # L3: one gold filing, two contexts, only DOC1 tagged -> anchors of DOC2 are attributed to the same filing
    q = {"relevant_doc_ids": ["A"], "must_include": ["revenue", "7,000"], "doc": {"accession": "A"},
         "contexts": {"DOC1": "Revenue was high.", "DOC2": "Backlog was 7,000."}}
    objs, _ = evidence_objects(q)
    assert set(objs) == {("A", "revenue"), ("A", "7,000")}, objs


if __name__ == "__main__":
    test_cases(); test_no_cross_candidate_join(); test_evidence_objects_per_filing(); test_evidence_objects_without_doc_fields()
    test_l3_second_context_same_filing()
    print(f"ok: {len(CASES)} matcher cases + 4 structural tests")
    for a, t, e in CASES:
        print(f"  {a!r:>22} vs {t!r:<34} -> {match(a, t)} ({normalize(t)!r})")
