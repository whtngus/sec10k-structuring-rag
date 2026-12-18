"""
Corpus package: build/load corpora (contents_allowed, contents_all, cleaned_full, summaries_kp).
"""
from .builder import build_or_load_corpus

__all__ = ["build_or_load_corpus"]
