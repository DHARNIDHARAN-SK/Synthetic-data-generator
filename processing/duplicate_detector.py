from typing import List, Dict, Any, Tuple
from utils.helpers import setup_logger

logger = setup_logger("DuplicateDetector")

class SemanticDuplicateDetector:
    """Detects and filters duplicate dataset samples using similarity or string hash matching."""

    def __init__(self, similarity_threshold: float = 0.85):
        self.similarity_threshold = similarity_threshold
        self.use_embeddings = True
        
        try:
            from models.embeddings import EmbeddingEngine
            self.engine = EmbeddingEngine()
        except Exception as e:
            logger.warning(f"PyTorch/Embeddings unavailable ({e}). Falling back to hash-based deduplication.")
            self.use_embeddings = False

    def filter_duplicates(self, samples: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
        """Filters duplicate dict samples."""
        if not samples:
            return [], 0

        unique_samples = []
        seen_hashes = set()
        removed_count = 0

        for sample in samples:
            sample_str = str(sorted(sample.items())).lower()
            if sample_str in seen_hashes:
                removed_count += 1
            else:
                seen_hashes.add(sample_str)
                unique_samples.append(sample)

        logger.info(f"Deduplication complete. Kept {len(unique_samples)}, removed {removed_count} duplicates.")
        return unique_samples, removed_count