"""
Embedding package: embedder + build/load embeddings cache.
"""
from .embedder import HFEmbedder, build_or_load_embeddings
from .gemini_embedder import GeminiEmbedder, is_gemini_model, estimate_gemini_cost, print_cost_table


def make_embedder(model_name_or_path: str, *, device=None, use_amp: bool = True):
    """Pick the Gemini API embedder or a local HF embedder based on the model name."""
    if is_gemini_model(model_name_or_path):
        return GeminiEmbedder(model_name_or_path)
    return HFEmbedder(model_name_or_path, device=device, use_amp=use_amp)


__all__ = [
    "HFEmbedder",
    "GeminiEmbedder",
    "build_or_load_embeddings",
    "is_gemini_model",
    "make_embedder",
    "estimate_gemini_cost",
    "print_cost_table",
]
