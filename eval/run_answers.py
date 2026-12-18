"""Fait passer tout le jeu d'évaluation dans le pipeline complet (rag_turn) et enregistre les réponses.

    python -m eval.run_answers --label v1
    python -m eval.run_answers --label v2 --router --rerank --mode dense

Chaque réponse est mise en cache dans eval/results/answers_<label>.jsonl : relancer la commande
ne reconsomme pas le quota Groq pour les questions déjà traitées (--fresh pour tout refaire).
"""
import argparse, json, time
from pathlib import Path
from groq import RateLimitError
from config import Settings
from rag.store import connect
from rag.retrieval import Retriever
from rag.generation import LLM
from rag.conversation import rag_turn
from rag import tracing
from eval.retrieval_eval import load_dataset

HERE = Path(__file__).parent


def call_with_backoff(fn, tries=6):
    """Quota gratuit Groq : ~8k tokens/minute. On attend au lieu d'échouer."""
    for attempt in range(tries):
        try:
            return fn()
        except RateLimitError:
            wait = 20 * (attempt + 1)
            print(f"  429 quota, pause {wait}s")
            time.sleep(wait)
    raise RuntimeError("quota Groq épuisé")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--split", choices=["dev", "test"], default=None)
    parser.add_argument("--mode", default="hybrid")
    parser.add_argument("--router", action="store_true", help="V2 : routeur au lieu de la réécriture V1")
    parser.add_argument("--rerank", action="store_true", help="V2 : reranking Pinecone")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    settings = Settings.load()
    reranker = None
    if args.rerank:
        from rag.rerank import PineconeReranker
        reranker = PineconeReranker(settings.pinecone_key)
    retriever, llm = Retriever(connect(settings), reranker), LLM(settings.groq_key, settings.model)
    router_llm = LLM(settings.groq_key, settings.router_model)
    out = HERE / "results" / f"answers_{args.label}_{settings.mode}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {} if args.fresh or not out.exists() else {
        r["id"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}

    fallbacks = 0
    for item in load_dataset(args.split):
        if item["id"] in done:
            continue
        with tracing.conversation(f"eval-{args.label}-{item['id']}", version=args.label, tags=["eval", item["category"]]):
            result = call_with_backoff(lambda: rag_turn(item["question"], item["history"], retriever, llm,
                                                        top_k=5, mode=args.mode, router_llm=router_llm,
                                                        use_router=args.router, rerank=args.rerank))
        row = {"id": item["id"], "question": item["question"], "answer": result["answer"],
               "standalone": result["standalone"], "route": result.get("route"),
               "cited": result.get("cited"), "invalid_citations": result.get("invalid_citations"),
               "abstained": result.get("abstained"), "unsupported": result.get("unsupported"),
               "trace_url": result.get("trace_url"), "diagnostics": result["diagnostics"],
               "hits": [{k: h.get(k) for k in ("doc_id", "location", "title", "authority", "score", "text")}
                        for h in result["hits"]]}
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        d = result["diagnostics"]
        print(f"{item['id']:<4} {result.get('route', '?'):<9} {d.get('route_source', ''):<8} "
              f"{d.get('rewrite_ms', 0):>5} ms | {result['standalone'][:70]}")
        fallbacks += d.get("route_source") == "fallback"
        if d.get("route_source") == "llm":
            time.sleep(6)   # free tier Groq : 10 requêtes/minute sur qwen, sinon le routeur tombe en secours
    tracing.flush()
    if fallbacks:
        print(f"ATTENTION : {fallbacks} message(s) routé(s) en secours (routeur indisponible) : "
              f"ces réponses mesurent V1, pas V2. Supprimer ces lignes du fichier et relancer.")
    print(f"→ {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
