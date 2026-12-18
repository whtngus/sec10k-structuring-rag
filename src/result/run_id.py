"""Run ID from config hash + result directory path."""
import hashlib
import json
from pathlib import Path
from typing import Optional

from .. import config


def _config_snapshot() -> dict:
    return {
        # folder names only, so a run id does not depend on where the data are stored
        "ROOT_DIR": config.ROOT_DIR.name,
        "QA_DIR": config.QA_DIR.name,
        "CACHE_DIR": config.CACHE_DIR.name,
        "K_LIST": config.K_LIST,
        "CHUNK_CHAR_LIMIT": config.CHUNK_CHAR_LIMIT,
        "CHUNK_CHAR_OVERLAP": config.CHUNK_CHAR_OVERLAP,
        "EMBED_MODEL_NAME_OR_PATH": config.EMBED_MODEL_NAME_OR_PATH,
        "EMBED_MAX_LENGTH": config.EMBED_MAX_LENGTH,
        "RERANK_MODEL_NAME_OR_PATH": config.RERANK_MODEL_NAME_OR_PATH,
        "RAG_BATCH_MODE": config.RAG_BATCH_MODE,
        "BATCH_ACCESSION_LIMIT": config.BATCH_ACCESSION_LIMIT,
        "BATCH_ACCESSION_SEED": config.BATCH_ACCESSION_SEED,
        "BATCH_MAX_CHUNKS_PER_FILING": config.BATCH_MAX_CHUNKS_PER_FILING,
        "MAX_Q": config.MAX_Q,
        "RERANK_TOPN": config.RERANK_TOPN,
        "QUERY_EMBED_BATCH_SIZE": config.QUERY_EMBED_BATCH_SIZE,
        "QUERY_MAX_LENGTH": config.QUERY_MAX_LENGTH,
        "M1_CORPUS_LIST": config.M1_CORPUS_LIST,
        "M2_CORPUS_LIST": config.M2_CORPUS_LIST,
        "M2_TOP_SUMM_CHUNKS": config.M2_TOP_SUMM_CHUNKS,
        "M2_TOP_DOCS": config.M2_TOP_DOCS,
        "M2_RR_TOPN_S1": config.M2_RR_TOPN_S1,
        "M2_RR_TOPN_S2": config.M2_RR_TOPN_S2,
        "M3_CORPUS_LIST": getattr(config, "M3_CORPUS_LIST", []),
        "M3_TOP_XBRL": getattr(config, "M3_TOP_XBRL", 50),
        "M3_RRF_K": getattr(config, "M3_RRF_K", 60),
        "M4_CORPUS_LIST": getattr(config, "M4_CORPUS_LIST", []),
        "SAMPLE_PER_LEVEL": config.SAMPLE_PER_LEVEL,
    }


def run_id_from_config() -> str:
    snapshot = _config_snapshot()
    raw = json.dumps(snapshot, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def result_dir(run_id: Optional[str] = None) -> Path:
    config.ensure_dirs()
    rid = run_id or run_id_from_config()
    return config.RESULTS_DIR / rid
