"""
Cross-encoder reranker (lazy load).
"""
from typing import List

import numpy as np
import torch

from . import config


class CrossEncoderReranker:
    def __init__(self, model_name_or_path: str, device: str = None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.model_name = model_name_or_path
        self.device = device or config.DEVICE
        self._loaded = False
        self.tok = None
        self.model = None

    def _ensure_loaded(self):
        if self._loaded:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.eval().to(self.device)
        self._loaded = True

    @torch.no_grad()
    def score_pairs(self, query: str, docs: List[str], batch_size: int = 16) -> np.ndarray:
        self._ensure_loaded()
        scores = []
        for i in range(0, len(docs), batch_size):
            batch_docs = docs[i : i + batch_size]
            enc = self.tok(
                [query] * len(batch_docs),
                batch_docs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            out = self.model(**enc)
            s = out.logits.squeeze(-1).detach().float().cpu().numpy()
            scores.append(s)
        return np.concatenate(scores, axis=0)
