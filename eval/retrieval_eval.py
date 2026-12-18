"""Benchmark retrieval : Recall@k, MRR et latence, sans LLM (gratuit, rapide, rejouable).

    python -m eval.retrieval_eval                      # dense, bm25, hybrid
    python -m eval.retrieval_eval --modes hybrid hybrid+rerank --label rerank

Un mode "xxx+rerank" retrouve 20 candidats avec xxx puis garde les 10 meilleurs selon le reranker.
Reranker Pinecone Starter : 500 requêtes/mois et 60/minute. Un mode +rerank = 1 requête par question.
"""
import argparse, json, statistics, time
from datetime import datetime
from pathlib import Path
from config import Settings
from rag.store import connect
from rag.retrieval import Retriever
from rag.rerank import PineconeReranker
from eval.metrics import recall_at_k, reciprocal_rank, first_relevant_rank

HERE = Path(__file__).parent
KS = (1, 3, 5, 10)


def load_dataset(split=None):
    rows = [json.loads(line) for line in open(HERE / "dataset.jsonl", encoding="utf-8")]
    return [r for r in rows if split in (None, r["split"])]


def evaluate(retriever, items, mode, top_k=10):
    per_item = []
    for item in items:
        start = time.perf_counter()
        base, _, rerank = mode.partition("+")
        hits = retriever.retrieve(item["standalone"], top_k, base, rerank=bool(rerank))
        ms = 1000 * (time.perf_counter() - start)
        per_item.append({"id": item["id"], "category": item["category"], "ms": round(ms),
                         "rank": first_relevant_rank(hits, item["evidence"]),
                         "rr": reciprocal_rank(hits, item["evidence"]),
                         **{f"recall@{k}": recall_at_k(hits, item["evidence"], k) for k in KS},
                         "top1_score": hits[0]["score"] if hits else None,
                         "top3": [f"{h['doc_id']} | {h['location']}" for h in hits[:3]]})
        if rerank:
            time.sleep(max(0, 1.1 - ms / 1000))  # rester sous 60 requêtes/minute (latence mesurée avant)
    n = len(per_item)
    summary = {f"recall@{k}": round(sum(r[f"recall@{k}"] for r in per_item) / n, 3) for k in KS}
    summary["mrr"] = round(sum(r["rr"] for r in per_item) / n, 3)
    times = sorted(r["ms"] for r in per_item)
    summary["latency_p50_ms"] = round(statistics.median(times))
    summary["latency_p95_ms"] = times[int(0.95 * (n - 1))]
    return summary, per_item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=["dense", "bm25", "hybrid"])
    parser.add_argument("--split", choices=["dev", "test"], default=None)
    parser.add_argument("--label", default="baseline")
    args = parser.parse_args()

    settings = Settings.load()
    store = connect(settings)
    reranker = PineconeReranker(settings.pinecone_key) if settings.pinecone_key else None
    retriever = Retriever(store, reranker)
    indexed = {c["doc_id"] for c in store.read_chunks()}
    items = [i for i in load_dataset(args.split) if i["evidence"] and i["standalone"]]
    # Questions sans réponse : on garde le score du 1er passage pour étudier les seuils de pertinence.
    negatives = [i for i in load_dataset(args.split) if i["should_abstain"]]
    skipped = [i["id"] for i in items if not {e["doc_id"] for e in i["evidence"]} <= indexed]
    items = [i for i in items if i["id"] not in skipped]
    retriever.retrieve("warm-up", 5, "hybrid")   # 1er appel = chargement modèle / connexion

    print(f"Index : {settings.mode} / {settings.collection} | {len(items)} questions"
          + (f" | ignorées (doc absent) : {', '.join(skipped)}" if skipped else ""))
    print(f"{'mode':<8}" + "".join(f"{'R@'+str(k):>7}" for k in KS) + f"{'MRR':>7}{'p50 ms':>8}{'p95 ms':>8}")
    report = {"date": datetime.now().isoformat(timespec="seconds"), "index": f"{settings.mode}/{settings.collection}",
              "label": args.label, "split": args.split or "all", "skipped": skipped, "modes": {}}
    for mode in args.modes:
        if "+rerank" in mode and not reranker:
            raise SystemExit("PINECONE_API_KEY manquante : le reranker est hébergé par Pinecone")
        summary, per_item = evaluate(retriever, items, mode)
        _, negative_items = evaluate(retriever, [{**n, "evidence": [{"doc_id": "-", "contains": "-"}]}
                                                 for n in negatives], mode)
        report["modes"][mode] = {"summary": summary, "items": per_item,
                                 "no_answer_top1_scores": {n["id"]: n["top1_score"] for n in negative_items}}
        print(f"{mode:<8}" + "".join(f"{summary['recall@'+str(k)]:>7.2f}" for k in KS)
              + f"{summary['mrr']:>7.2f}{summary['latency_p50_ms']:>8}{summary['latency_p95_ms']:>8}")

    out = HERE / "results" / f"retrieval_{args.label}_{settings.mode}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out.relative_to(HERE.parent)}")
    store.close()


if __name__ == "__main__":
    main()
