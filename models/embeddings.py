from utils.helpers import setup_logger

logger = setup_logger("EmbeddingEngine")

class EmbeddingEngine:
    """Wrapper for sentence transformers embeddings with lazy safe loading."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            import torch
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.is_ready = True
        except Exception as e:
            logger.warning(f"Failed to load SentenceTransformer: {e}")
            self.is_ready = False

    def get_embeddings(self, texts: list):
        if not self.is_ready:
            return []
        return self.model.encode(texts)