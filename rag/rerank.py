"""Reranking avec le modèle hébergé par Pinecone (gratuit sur le plan Starter, quota mensuel).

Le retrieval (dense/BM25) compare la question et le passage SÉPARÉMENT (vecteurs, mots).
Le reranker lit la question ET le passage ENSEMBLE (cross-encoder) : plus précis, plus lent.
D'où le schéma classique : retrouver large (20 candidats) puis reranker pour garder les 5 meilleurs.
Bonus : son score (0 à 1) est comparable d'une question à l'autre, contrairement au RRF.
"""
from rag.tracing import observe, log_step

RERANK_MODEL = "pinecone-rerank-v0"


class PineconeReranker:
    def __init__(self, key, model=RERANK_MODEL):
        from pinecone import Pinecone
        if not key:
            raise ValueError("Configurer PINECONE_API_KEY (le reranker est hébergé par Pinecone)")
        self.pc = Pinecone(api_key=key)
        self.model = model

    @observe("rerank")
    def rerank(self, question, hits, top_n=5):
        if not hits:
            return []
        result = self.pc.inference.rerank(model=self.model, query=question,
                                          documents=[h["text"] for h in hits],
                                          top_n=min(top_n, len(hits)), return_documents=False)
        reranked = [{**hits[r.index], "retrieval_score": hits[r.index]["score"],
                     "retrieval_rank": r.index + 1, "score": float(r.score)} for r in result.data]
        log_step(input={"question": question, "candidates": len(hits)},
                 output=[{"doc": h["doc_id"], "location": h["location"], "avant": h["retrieval_rank"],
                          "score": round(h["score"], 3)} for h in reranked])
        return reranked
