"""Stockage vectoriel. Deux classes avec les mêmes méthodes : le reste du code ne voit pas la différence.

- QdrantStore   : mode local. Index embarqué dans .index/, vecteurs E5 calculés sur le PC.
- PineconeStore : mode cloud. Index Pinecone, vecteurs E5 calculés par Pinecone (inférence intégrée).

Méthodes communes : exists, create, count, add, delete_ids, search, read_chunks, close.
Aucun document original n'est nécessaire à la recherche : le texte est dans les métadonnées.
"""
from config import DIM

PINECONE_MODEL = "multilingual-e5-large"   # E5 hébergé par Pinecone (1024 dimensions)
NAMESPACE = "prusa"                         # sous-ensemble de l'index Pinecone


class QdrantStore:
    def __init__(self, client, name, encoder):
        self.client, self.name, self.encoder = client, name, encoder

    def exists(self):
        return self.client.collection_exists(self.name)

    def create(self):
        from qdrant_client import models
        if not self.exists():
            self.client.create_collection(self.name, vectors_config=models.VectorParams(
                size=DIM, distance=models.Distance.COSINE))
        config = self.client.get_collection(self.name).config.params.vectors
        if config.size != DIM or config.distance != models.Distance.COSINE:
            raise ValueError("Collection incompatible avec E5 : utiliser une nouvelle collection")

    def count(self):
        return self.client.count(self.name, exact=True).count

    def add(self, chunks):
        from qdrant_client import models
        vectors = self.encoder.passages([c["text"] for c in chunks])
        self.client.upsert(self.name, wait=True, points=[models.PointStruct(
            id=c["chunk_id"], vector=v, payload=c) for c, v in zip(chunks, vectors)])

    def delete_ids(self, ids):
        from qdrant_client import models
        self.client.delete(self.name, models.PointIdsList(points=list(ids)), wait=True)

    def search(self, question, top_k=5, authority=None):
        from qdrant_client import models
        source_filter = None
        if authority:
            source_filter = models.Filter(must=[models.FieldCondition(
                key="authority", match=models.MatchValue(value=authority))])
        result = self.client.query_points(self.name, query=self.encoder.query(question),
                                          query_filter=source_filter, limit=top_k)
        return [{**p.payload, "score": float(p.score)} for p in result.points]

    def read_chunks(self):
        # Scroll paginé, sans vecteurs. Le BM25 utilise le texte des payloads.
        chunks, offset = [], None
        while True:
            points, offset = self.client.scroll(self.name, offset=offset, limit=128,
                                                with_payload=True, with_vectors=False)
            chunks.extend(p.payload for p in points)
            if offset is None:
                return sorted(chunks, key=lambda c: c["chunk_id"])

    def close(self):
        self.client.close()


class PineconeStore:
    def __init__(self, pc, name):
        self.pc, self.name = pc, name
        self.index = pc.Index(name) if pc.has_index(name) else None

    def exists(self):
        return self.index is not None

    def create(self):
        # Index « intégré » : on envoie du texte, Pinecone calcule les vecteurs E5.
        # Offre gratuite (Starter) : AWS us-east-1 uniquement.
        if not self.exists():
            self.pc.create_index_for_model(name=self.name, cloud="aws", region="us-east-1",
                embed={"model": PINECONE_MODEL, "field_map": {"text": "text"}})
            self.index = self.pc.Index(self.name)

    def count(self):
        namespaces = self.index.describe_index_stats().namespaces
        return namespaces[NAMESPACE].vector_count if NAMESPACE in namespaces else 0

    def add(self, chunks):
        self.index.upsert_records(namespace=NAMESPACE,
                                  records=[{"_id": str(c["chunk_id"]), **c} for c in chunks])

    def delete_ids(self, ids):
        self.index.delete(ids=[str(i) for i in ids], namespace=NAMESPACE)

    def search(self, question, top_k=5, authority=None):
        source_filter = {"authority": {"$eq": authority}} if authority else None
        response = self.index.search(namespace=NAMESPACE, top_k=top_k,
                                     inputs={"text": question}, filter=source_filter)
        return [{**self._clean(hit.fields), "score": float(hit.score)} for hit in response.result.hits]

    def read_chunks(self):
        # list() donne les identifiants page par page, fetch() leurs métadonnées.
        chunks = []
        for page in self.index.list(namespace=NAMESPACE):
            ids = [v.id for v in page.vectors]
            fetched = self.index.fetch(ids=ids, namespace=NAMESPACE)
            chunks.extend(self._clean(v.metadata) for v in fetched.vectors.values())
        return sorted(chunks, key=lambda c: c["chunk_id"])

    def close(self):
        pass

    @staticmethod
    def _clean(fields):
        # Pinecone renvoie les nombres en float (3.0) : on remet chunk_id en entier.
        return {**fields, "chunk_id": int(fields["chunk_id"])}


def connect(settings):
    if settings.mode == "cloud":
        if not settings.pinecone_key:
            raise ValueError("Configurer PINECONE_API_KEY")
        from pinecone import Pinecone
        return PineconeStore(Pinecone(api_key=settings.pinecone_key), settings.collection)
    from qdrant_client import QdrantClient
    from rag.embeddings import LocalEncoder
    return QdrantStore(QdrantClient(path=str(settings.local_path)), settings.collection, LocalEncoder())
