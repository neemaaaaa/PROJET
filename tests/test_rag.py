from rag.retrieval import fuse_rankings, tokenize
from rag.generation import format_context
from rag.conversation import rag_turn, rewrite_question
from rag.ingestion import split_sections, split_log


def test_fusion():
    a, b, c = ({"chunk_id": i} for i in range(3))
    assert [x["chunk_id"] for x in fuse_rankings([[a,b],[c,b]], 3)][0] == 1
    assert len(fuse_rankings([[a,b],[c,b]], 2)) == 2


def test_tokenize():
    assert tokenize("M310 S0 /dev/ttyAMA0 3.14.1+8237") == ["m310", "s0", "/dev/ttyama0", "3.14.1+8237"]


def test_format_context():
    hit = {"doc_id":"x", "location":"p.2", "authority":"manufacturer", "text":"preuve"}
    assert format_context([hit]) == "[1] x | p.2 | manufacturer\npreuve"


def test_sections_and_logs():
    assert split_sections("# A\nTexte\n## B\nAutre") == ["# A\nTexte", "## B\nAutre"]
    blocks = split_log("12:00:00 start\ncontinuation\n12:01:00 end")
    assert len(blocks) == 2 and "continuation" in blocks[0][1]


class FakeLLM:
    def ask_llm(self, messages, **kwargs):
        return "réponse [1]", {"input_tokens": 5}

class FakeRetriever:
    def retrieve(self, *args, **kwargs):
        return [{"doc_id":"x", "location":"p.2", "authority":"manufacturer", "text":"preuve"}]


def test_conversation_keeps_last_six_messages():
    history = []
    for i in range(4):
        result = rag_turn(str(i), history, FakeRetriever(), FakeLLM(), rewrite=False)
        history = result["history"]
    assert len(history) == 6 and history[0]["content"] == "1"
    assert result["standalone"] == "3"
    assert rewrite_question("x", [], FakeLLM()) == ("x", {})


# --- Intégration hors ligne : QdrantStore en mémoire + encodeur factice, sans réseau ---
import hashlib
from qdrant_client import QdrantClient
from rag.retrieval import Retriever
from rag.store import QdrantStore
from rag.generation import rag_answer, ABSTAIN
from config import DIM


class FakeEncoder:
    """Vecteur déterministe : un mot = une dimension (hachage). Suffisant pour tester la plomberie."""
    def vector(self, text):
        v = [0.0] * DIM
        for word in tokenize(text):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def passages(self, texts):
        return [self.vector(t) for t in texts]

    def query(self, question):
        return self.vector(question)


def make_retriever(n=300):
    # n > 128 oblige read_chunks à paginer (limit=128).
    texts = ["filler numéro %d" % i for i in range(n)]
    texts[3], texts[200] = "acétone plaque texturée nettoyage", "M310 S0 protection thermique"
    store = QdrantStore(QdrantClient(":memory:"), "t", FakeEncoder())
    store.create()
    store.add([{"chunk_id": i, "doc_id": f"d{i}", "title": "T", "location": "p.1", "text": t,
                "authority": "manufacturer" if i % 2 else "community"}
               for i, t in enumerate(texts)])
    return Retriever(store)


def test_read_chunks_paginates_and_sorts():
    retriever = make_retriever()
    chunks = retriever.store.read_chunks()
    assert [c["chunk_id"] for c in chunks] == list(range(300))


def test_all_modes_and_authority_filter():
    retriever = make_retriever()
    for mode in ("dense", "bm25", "hybrid"):
        assert retriever.retrieve("M310 S0", 3, mode)[0]["chunk_id"] == 200
    # chunk 3 est « manufacturer », chunk 200 est « community »
    hits = retriever.retrieve("acétone", 5, "hybrid", "manufacturer")
    assert hits[0]["chunk_id"] == 3 and all(h["authority"] == "manufacturer" for h in hits)
    assert retriever.retrieve("M310", 5, "bm25", "manufacturer") == []


def test_unknown_mode_fails_and_empty_hits_abstain():
    retriever = make_retriever()
    try:
        retriever.retrieve("x", 1, "inconnu")
        assert False
    except KeyError:
        pass
    answer, usage = rag_answer("q", [], FakeLLM())
    assert answer == ABSTAIN and usage == {}


def test_llm_error_is_propagated_and_history_untouched():
    class Failing(FakeLLM):
        def ask_llm(self, *a, **k):
            raise RuntimeError("429")
    history = [{"role": "user", "content": "a"}]
    try:
        rag_turn("b", history, FakeRetriever(), Failing(), rewrite=False)
        assert False
    except RuntimeError:
        assert history == [{"role": "user", "content": "a"}]
