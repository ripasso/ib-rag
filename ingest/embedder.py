from typing import List

from sentence_transformers import SentenceTransformer

from config import CONFIG


class Embedder:
    """Wrapper around sentence-transformers for generating embeddings."""

    def __init__(self, model_name: str = CONFIG["embedding"]["model"]):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts."""
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query string."""
        embedding = self.model.encode(query)
        return embedding.tolist()

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()
