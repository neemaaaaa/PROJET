"""Métriques de retrieval. Une preuve = (doc_id, phrase exacte) : elle survit au re-chunking,
contrairement à un chunk_id positionnel."""
import re


def normalize(text):
    return re.sub(r"\s+", " ", text).lower()


def matches(hit, evidence):
    """Vrai si le passage retrouvé contient la preuve attendue."""
    return hit["doc_id"] == evidence["doc_id"] and normalize(evidence["contains"]) in normalize(hit["text"])


def recall_at_k(hits, evidences, k):
    """Part des preuves attendues présentes dans les k premiers passages (0 à 1).

    hits      : passages retrouvés, du meilleur au moins bon  [{"doc_id", "text", ...}, ...]
    evidences : preuves attendues                              [{"doc_id", "contains"}, ...]

    Exemple : 2 preuves attendues, une seule trouvée dans hits[:k]  → 0.5
    Pas de preuve attendue (question hors corpus)                   → None (la question ne compte pas)

    Pseudo-code :
        si evidences est vide : renvoyer None
        trouvées = les preuves e pour lesquelles AU MOINS UN hit de hits[:k] vérifie matches(hit, e)
        renvoyer len(trouvées) / len(evidences)
    """
    if not evidences:
        return None
    found = sum(any(matches(h, e) for h in hits[:k]) for e in evidences)
    return found / len(evidences)


def reciprocal_rank(hits, evidences):
    """1/rang du premier passage pertinent, 0 si aucun. Moyenné sur le jeu = MRR.

    Le rang commence à 1 : pertinent en 1re position → 1.0, en 2e → 0.5, en 4e → 0.25.
    « Pertinent » = le passage contient au moins une des preuves attendues.

    Pseudo-code :
        pour rang, hit dans hits (rang à partir de 1) :
            si une des preuves matche ce hit : renvoyer 1 / rang
        renvoyer 0.0
    """
    for rank, hit in enumerate(hits, 1):
        if any(matches(hit, e) for e in evidences):
            return 1 / rank
    return 0.0


def first_relevant_rank(hits, evidences):
    rr = reciprocal_rank(hits, evidences)
    return round(1 / rr) if rr else None
