"""LLM-as-a-judge : un second modèle (plus gros) note les réponses enregistrées par run_answers.

    python -m eval.judge eval/results/answers_v2_local.jsonl

Trois questions séparées, parce qu'elles ne mesurent pas la même chose :
- correct  : la réponse dit-elle la même chose que la réponse attendue du dataset ?
- fidèle   : chaque affirmation est-elle appuyée par les passages fournis au LLM ? (hallucination)
- citations: les passages cités [n] soutiennent-ils vraiment la phrase qui les cite ?

Une réponse peut être fidèle et fausse (le bon passage n'a pas été retrouvé),
ou correcte et infidèle (le LLM a répondu de mémoire). Le juge est un LLM : il se trompe aussi.
Résultats mis en cache dans *_judge.jsonl (quota Groq gratuit).
"""
import json, sys, time
from groq import RateLimitError
from config import Settings
from rag.generation import LLM
from rag.citations import is_abstention
from eval.retrieval_eval import load_dataset

JUDGE_MODEL = "openai/gpt-oss-120b"   # autre modèle que le générateur = autre quota, autre "avis"

SYSTEM_JUDGE = """Tu évalues la réponse d'un assistant documentaire. Sois strict et factuel.
Réponds uniquement en JSON :
{"correct": 0|0.5|1, "faithful": 0|1, "citations_ok": 0|1, "unsupported_claims": ["..."], "reason": "..."}
- correct : 1 si la réponse donne l'information de la RÉPONSE ATTENDUE (formulation libre),
  0.5 si partielle, 0 si fausse, contradictoire ou si elle s'abstient alors qu'une réponse est attendue.
- faithful : 1 si TOUTES les affirmations factuelles de la réponse sont appuyées par les PASSAGES.
  Liste dans unsupported_claims celles qui ne le sont pas. Une abstention est fidèle.
- citations_ok : 1 si chaque [n] renvoie à un passage qui soutient la phrase qui le cite (1 si aucune citation).
- reason : une phrase."""


def judge_prompt(item, row):
    passages = "\n\n".join(f"[{n}] {h['text'][:1500]}" for n, h in enumerate(row["hits"], 1))
    return (f"QUESTION : {row['standalone']}\n\nRÉPONSE ATTENDUE : {item['expected_answer']}\n\n"
            f"PASSAGES FOURNIS À L'ASSISTANT :\n{passages or '(aucun)'}\n\nRÉPONSE À ÉVALUER :\n{row['answer']}")


def judge(item, row, llm):
    messages = [{"role": "system", "content": SYSTEM_JUDGE},
                {"role": "user", "content": judge_prompt(item, row)}]
    for attempt in range(6):
        try:
            text, usage = llm.ask_llm(messages, max_tokens=1500, temperature=0, json_mode=True)
            return json.loads(text) | {"judge_tokens": usage["input_tokens"] + usage["output_tokens"]}
        except RateLimitError:
            time.sleep(20 * (attempt + 1))
        except json.JSONDecodeError:
            return {"error": "json invalide"}
    raise RuntimeError("quota Groq épuisé")


def apply_rules(verdict, row):
    """Ce que le code sait, on ne le demande pas au LLM. Une abstention n'affirme rien : elle est fidèle.
    Le prompt le dit déjà, et le juge l'ignorait quand même 3 fois sur 4 (e08, e11, f02 ; e10 OK)."""
    if is_abstention(row["answer"]) and verdict.get("faithful") == 0:
        verdict |= {"faithful_llm": 0, "faithful": 1}
    return verdict


def main(path):
    items = {i["id"]: i for i in load_dataset()}
    out = path.replace(".jsonl", "_judge.jsonl")
    try:
        done = {r["id"] for r in map(json.loads, open(out, encoding="utf-8"))}
    except FileNotFoundError:
        done = set()
    llm = LLM(Settings.load().groq_key, JUDGE_MODEL)
    for row in map(json.loads, open(path, encoding="utf-8")):
        if row["id"] in done or not row["hits"]:          # chitchat / clarify : rien à juger
            continue
        verdict = {"id": row["id"], "category": items[row["id"]]["category"]} | judge(items[row["id"]], row, llm)
        verdict = apply_rules(verdict, row)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(verdict, ensure_ascii=False) + "\n")
        print(f"{row['id']:<4} correct={verdict.get('correct')} fidèle={verdict.get('faithful')} "
              f"citations={verdict.get('citations_ok')} | {verdict.get('reason', '')[:80]}")

    rows = [r for r in map(json.loads, open(out, encoding="utf-8")) if "error" not in r]
    for key in ("correct", "faithful", "citations_ok"):
        print(f"  {key:<13} {sum(r[key] for r in rows) / len(rows):.2f}  (n={len(rows)})")


if __name__ == "__main__":
    main(sys.argv[1])
