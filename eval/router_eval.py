"""Évalue le routeur sur eval/router_cases.jsonl : route attendue vs route obtenue.

    python -m eval.router_eval

Attention au quota Groq : 1 appel LLM par cas (sauf règles), 10 requêtes/minute sur le free tier.
"""
import json
import time
from pathlib import Path
from config import Settings
from rag.generation import LLM
from rag.router import route_message

CASES = Path(__file__).parent / "router_cases.jsonl"


def main():
    settings = Settings.load()
    llm = LLM(settings.groq_key, settings.router_model)
    cases = [json.loads(line) for line in CASES.open(encoding="utf-8")]
    ok = 0
    for case in cases:
        start = time.perf_counter()
        decision = route_message(case["message"], case["history"], llm)
        ms = (time.perf_counter() - start) * 1000
        good = decision["route"] == case["expected_route"]
        ok += good
        detail = decision.get("query") or decision.get("reply") or ""
        print(f"{'OK' if good else 'KO'}  {case['id']}  {case['message'][:45]:45}  "
              f"→ {decision['route']:9} {decision['source']:8} {ms:5.0f} ms  {detail[:60]}")
        if decision["source"] == "llm":
            time.sleep(6.5)  # free tier : 10 requêtes / minute
    print(f"\n{ok}/{len(cases)} routes correctes")


if __name__ == "__main__":
    main()
