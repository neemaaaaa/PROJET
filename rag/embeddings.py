"""Même E5 que dans le notebook, calculé sur le PC (mode local).
En mode cloud, Pinecone calcule lui-même les vecteurs : pas de PyTorch dans le runtime cloud."""
from config import E5_MODEL

class LocalEncoder:
    def __init__(self):
        # Import tardif : sentence-transformers n'est installé qu'avec requirements-local.txt.
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(E5_MODEL, device="cpu")
        self.tokenizer = self.model.tokenizer

    def passages(self, texts):
        return self.model.encode(["passage: " + t for t in texts],
                                 normalize_embeddings=True, batch_size=32,
                                 show_progress_bar=True).tolist()

    def query(self, question):
        return self.model.encode("query: " + question, normalize_embeddings=True).tolist()
