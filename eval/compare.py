"""Compare deux résultats enregistrés : est-ce que ma modification améliore ou casse quelque chose ?

    # retrieval : même méthode, deux versions (ou deux méthodes dans le même fichier)
    python -m eval.compare eval/results/retrieval_baseline_local.json eval/results/retrieval_rerank_local.json
    # réponses : contrôles déterministes (+ juge LLM si les fichiers *_judge.jsonl existent)
    python -m eval.compare eval/results/answers_v1_local.jsonl eval/results/answers_v2_local.jsonl

Sort avec le code 1 si le MRR baisse de plus de TOLERANCE : utilisable comme garde-fou avant un merge.
Aucun appel LLM : on compare des fichiers déjà calculés.
"""
import json
import sys
from pathlib import Path

TOLERANCE = 0.02   # en dessous, c'est du bruit sur 38 questions


def compare_retrieval(old, new):
    old, new = json.load(open(old, encoding="utf-8")), json.load(open(new, encoding="utf-8"))
    regression = False
    print(f"{'méthode':16} {'MRR avant':>9} {'après':>7} {'R@5 avant':>10} {'après':>7} {'p50 ms':>14}")
    for mode, after in new["modes"].items():
        before = old["modes"].get(mode) or old["modes"].get(mode.split("+")[0])
        if not before:
            continue
        b, a = before["summary"], after["summary"]
        flag = ""
        if a["mrr"] < b["mrr"] - TOLERANCE:
            flag, regression = "  ← RÉGRESSION", True
        print(f"{mode:16} {b['mrr']:9.3f} {a['mrr']:7.3f} {b['recall@5']:10.3f} {a['recall@5']:7.3f} "
              f"{b['latency_p50_ms']:6} → {a['latency_p50_ms']:<6}{flag}")
        ranks = {i["id"]: i["rank"] for i in before["items"]}
        for item in after["items"]:
            was, now = ranks.get(item["id"]), item["rank"]
            if was != now and (now is None or (was is not None and now > was)):
                print(f"    {item['id']} : rang {was} → {now}")
    return regression


def load_rows(path):
    path = Path(path)
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, path.open(encoding="utf-8"))}


def compare_answers(old, new):
    from eval.answer_checks import check
    from eval.retrieval_eval import load_dataset
    items = {i["id"]: i for i in load_dataset()}
    before, after = load_rows(old), load_rows(new)
    common = sorted(set(before) & set(after))
    print(f"{len(common)} questions communes ({len(before)} avant, {len(after)} après)\n")
    keys = ("route_ok", "abstain_ok", "evidence_cited")
    for key in keys:
        flips = []
        for i in common:
            b, a = check(items[i], before[i])[key], check(items[i], after[i])[key]
            if b is not None and a is not None and b != a:
                flips.append(f"{i} {'✓' if a else '✗'}")
        print(f"  {key:16} changements : {', '.join(flips) or 'aucun'}")
    judge_b, judge_a = (load_rows(str(p).replace(".jsonl", "_judge.jsonl")) for p in (old, new))
    if judge_b and judge_a:
        both = sorted(set(judge_b) & set(judge_a))
        print(f"\n  juge LLM sur {len(both)} questions communes (indicatif, pas une vérité)")
        for key in ("correct", "faithful", "citations_ok"):
            avg = lambda rows: sum(rows[i][key] for i in both) / len(both)
            worse = [i for i in both if judge_a[i][key] < judge_b[i][key]]
            print(f"  {key:13} {avg(judge_b):.2f} → {avg(judge_a):.2f}   en baisse : {', '.join(worse) or 'aucune'}")
    return False


def main(old, new):
    regression = compare_retrieval(old, new) if old.endswith(".json") else compare_answers(old, new)
    sys.exit(1 if regression else 0)


if __name__ == "__main__":
    main(*sys.argv[1:3])
