"""ragtrust - offline trust scoring for RAG pipelines."""
from .scorer import Chunk, ChunkResult, ClaimResult, Config, Flag, TrustReport, TrustScorer, normalize_chunks
from .calibrate import evaluate

__all__ = ["TrustScorer", "Config", "TrustReport", "ClaimResult", "ChunkResult", "Flag", "Chunk",
           "normalize_chunks", "evaluate"]
__version__ = "0.1.0"
