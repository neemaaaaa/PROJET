"""Contrôles automatiques SANS LLM sur les réponses enregistrées (gratuits, déterministes).

    python -m eval.answer_checks eval/results/answers_v1_local.jsonl

- routage : a-t-on cherché alors qu'il ne fallait pas (bonjour, merci…) ?
- abstention : refuse-t-on quand la réponse n'est pas dans le corpus ? répond-on quand elle y est ?
- citations : numéros invalides, nombre de sources affichées vs réellement citées
- preuve : le passage attendu a-t-il été retrouvé ? a-t-il été CITÉ ?
"""
import json, sys
from collections import Counter
from rag.citations import check_citations, is_abstention
from eval.metrics import matches
from eval.retrieval_eval import load_dataset


def check(item, row):
    hits = row["hits"]
    searched = bool(hits) or row.get("route") in (None, "question", "followup")
    valid, invalid = check_citations(row["answer"], len(hits))
    abstained = searched and is_abstention(row["answer"])
    # V1 affichait un lien par document retrouvé ; V2 seulement les passages cités.
    shown = len(valid) if row.get("cited") is not None else len({h["title"] for h in hits})
    evidence = item["evidence"]
    return {
        "id": item["id"], "category": item["category"],
        "route_ok": (item["expected_route"] in ("chitchat", "clarify")) == (not searched),
        "searched_for_nothing": item["expected_route"] == "chitchat" and searched,
        "abstain_ok": abstained == item["should_abstain"] if item["expected_route"] == "question" else None,
        "invalid_citations": invalid,
        "sources_shown": shown, "passages_cited": len(valid),
        "evidence_retrieved": any(matches(h, e) for h in hits for e in evidence) if evidence else None,
        "evidence_cited": any(matches(hits[n - 1], e) for n in valid for e in evidence) if evidence else None,
    }


def rate(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return f"{sum(values)}/{len(values)}" if values else "-"


def main(path):
    items = {i["id"]: i for i in load_dataset()}
    rows = [check(items[r["id"]], r) for r in map(json.loads, open(path, encoding="utf-8"))]
    answerable = [r for r in rows if r["evidence_retrieved"] is not None]
    print(f"{path}  ({len(rows)} réponses)")
    print(f"  routage correct                   {rate(rows, 'route_ok')}")
    print(f"  recherche inutile (bonjour…)      {rate(rows, 'searched_for_nothing')}")
    print(f"  abstention correcte               {rate(rows, 'abstain_ok')}")
    print(f"  réponses avec citation invalide   {sum(bool(r['invalid_citations']) for r in rows)}")
    print(f"  sources affichées / citées (moy.) {sum(r['sources_shown'] for r in rows)/len(rows):.1f}"
          f" / {sum(r['passages_cited'] for r in rows)/len(rows):.1f}")
    print(f"  preuve retrouvée                  {rate(answerable, 'evidence_retrieved')}")
    print(f"  preuve citée                      {rate(answerable, 'evidence_cited')}")
    failures = [r["id"] for r in rows if r["route_ok"] is False or r["abstain_ok"] is False]
    print(f"  à regarder : {', '.join(failures) or 'rien'}")
    out = path.replace(".jsonl", "_checks.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
