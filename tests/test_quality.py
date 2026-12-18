"""Tests S4 : routeur, citations, métriques. Sans réseau ni clé : ils tournent dans la CI."""
from rag.router import route_by_rules, parse_decision, route_message
from rag.citations import cited_numbers, check_citations, is_abstention
from rag.conversation import rag_turn
from rag.generation import ABSTAIN
from eval.metrics import recall_at_k, reciprocal_rank


class ScriptedLLM:
    """Renvoie des réponses écrites à l'avance et compte les appels."""
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def ask_llm(self, messages, **kwargs):
        self.calls += 1
        return self.answers.pop(0), {"input_tokens": 10, "output_tokens": 5}


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def retrieve(self, question, *args, **kwargs):
        self.queries.append(question)
        return [{"doc_id": f"d{i}", "location": "p.1", "authority": "manufacturer", "title": f"T{i}",
                 "text": "preuve", "score": 0.9} for i in range(5)]


HISTORY = [{"role": "user", "content": "Que se passe-t-il dans #5201 ?"},
           {"role": "assistant", "content": "OctoPrint ne se connecte pas [1]."}]


def test_rules_catch_small_talk_only():
    for message in ["bonjour", "Merci !", "  ok.", "Salut 👋"]:
        assert route_by_rules(message) == "chitchat"
    for message in ["bonjour, comment nettoyer le PEI ?", "merci, et pour la MK4 ?", "M310"]:
        assert route_by_rules(message) is None


def test_parse_decision_is_robust():
    assert parse_decision('{"route": "followup", "query": "Q autonome"}', "Q")["query"] == "Q autonome"
    assert parse_decision('Voici : {"route":"chitchat","query":""} fin', "x")["route"] == "chitchat"
    # JSON cassé ou route inconnue : on cherche quand même avec le message d'origine.
    for broken in ["pas du json", '{"route": "autre"}', ""]:
        assert parse_decision(broken, "msg") == {"route": "question", "query": "msg", "parse_error": True}


def test_bonjour_after_technical_turn_does_not_search():
    retriever, llm, router = FakeRetriever(), ScriptedLLM(), ScriptedLLM()
    result = rag_turn("bonjour", HISTORY, retriever, llm, router_llm=router, use_router=True)
    assert result["route"] == "chitchat" and result["hits"] == []
    assert retriever.queries == [] and llm.calls == 0 and router.calls == 0   # règles : 0 appel LLM


def test_followup_uses_rewritten_query():
    retriever = FakeRetriever()
    router = ScriptedLLM('{"route": "followup", "query": "Quelle version d\'OctoPrint dans #5201 ?"}')
    result = rag_turn("Et la version ?", HISTORY, retriever, ScriptedLLM("1.10.3 [1]"),
                      router_llm=router, use_router=True)
    assert retriever.queries == ["Quelle version d'OctoPrint dans #5201 ?"]
    assert result["cited"] == [1] and not result["abstained"]


def test_clarify_returns_question_without_search():
    retriever = FakeRetriever()
    router = ScriptedLLM('{"route": "clarify", "query": "De quelle température parlez-vous ?"}')
    result = rag_turn("Quelle température ?", [], retriever, ScriptedLLM(), router_llm=router, use_router=True)
    assert result["answer"] == "De quelle température parlez-vous ?" and retriever.queries == []


def test_router_down_falls_back_to_search():
    class BrokenLLM:
        def ask_llm(self, *args, **kwargs):
            raise RuntimeError("429 quota")
    retriever = FakeRetriever()
    result = rag_turn("Comment nettoyer le PEI ?", [], retriever, ScriptedLLM("Eau savonneuse [1]"),
                      router_llm=BrokenLLM(), use_router=True)
    assert retriever.queries == ["Comment nettoyer le PEI ?"] and result["cited"] == [1]


def test_citations():
    assert cited_numbers("Oui [1]. Voir aussi [2, 4] et [2][3].") == [1, 2, 3, 4]
    assert check_citations("Voir [1] et [7].", 5) == ([1], [7])
    assert cited_numbers("Pas de citation") == []
    assert cited_numbers("Non, pas supporté【4】.") == [4]          # vu avec gpt-oss-120b
    assert is_abstention(ABSTAIN) and not is_abstention("Utilisez l'acétone [1].")


def test_abstention_and_unsupported_flags():
    result = rag_turn("Bambu ?", [], FakeRetriever(), ScriptedLLM(ABSTAIN), rewrite=False)
    assert result["abstained"] and not result["unsupported"]
    result = rag_turn("Q ?", [], FakeRetriever(), ScriptedLLM("Réponse sans source."), rewrite=False)
    assert result["unsupported"] and result["cited"] == []
    # Refus « bavards » de V1 : à détecter aussi, sinon l'éval compte un refus comme une réponse.
    assert is_abstention("L’information demandée n’est pas présente dans les extraits fournis.")
    assert is_abstention("Les extraits fournis ne contiennent aucune instruction spécifique.")
    assert not is_abstention("Non, l'acétone ne doit pas être utilisée sur une plaque texturée [1].")


def test_retrieval_metrics():
    hits = [{"doc_id": "a", "text": "rien"}, {"doc_id": "b", "text": "La  preuve\nexacte"}]
    evidence = [{"doc_id": "b", "contains": "preuve exacte"}]
    assert recall_at_k(hits, evidence, 1) == 0 and recall_at_k(hits, evidence, 2) == 1
    assert reciprocal_rank(hits, evidence) == 0.5
    assert reciprocal_rank(hits, [{"doc_id": "a", "contains": "absent"}]) == 0
    assert recall_at_k(hits, [], 5) is None
