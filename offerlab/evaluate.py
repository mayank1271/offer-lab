"""Score retrieval, answers, refusals, speed and cost on data/testset.json.

python -m offerlab.evaluate --backends chroma llamaindex --models openai/gpt-oss-20b openai/gpt-oss-120b
"""
import argparse
import json
import re
import statistics
from pathlib import Path

from .assistant import NOT_FOUND, answer

ROOT = Path(__file__).resolve().parent.parent

def has_fact(text: str, fact: str) -> bool:
    """True if any '|' alternative appears as a whole token ('5' must not match '500')."""
    return any(re.search(rf"(?<![\w,.]){re.escape(a)}(?![\w]|[,.]\d)", text, re.I) for a in fact.split("|"))

def retrieval_scores(testset, retriever, k=3):
    ranks = []
    for case in (c for c in testset if c["offer"]):
        ids = [i for i, _ in retriever.search(case["question"], k)]
        ranks.append(ids.index(case["offer"]) + 1 if case["offer"] in ids else 0)
    n = len(ranks)
    return {"hit@1": sum(r == 1 for r in ranks) / n, f"hit@{k}": sum(r > 0 for r in ranks) / n,
            "mrr": sum(1 / r for r in ranks if r) / n}

def answer_scores(testset, retriever, llm):
    rows = []
    for case in testset:
        out = answer(case["question"], retriever, llm)
        refused = NOT_FOUND in out["text"]
        if case["offer"]:
            ok = not refused and all(has_fact(out["text"], f) for f in case["facts"])
        else:
            ok = refused
        rows.append({**case, "reply": out["text"], "correct": ok,
                     "seconds": out["seconds"], "cost": out["cost"]})
    known = [r for r in rows if r["offer"]]
    unknown = [r for r in rows if not r["offer"]]
    summary = {"answer_accuracy": sum(r["correct"] for r in known) / len(known),
               "refusal_accuracy": sum(r["correct"] for r in unknown) / len(unknown),
               "median_seconds": statistics.median(r["seconds"] for r in rows),
               "total_cost_usd": sum(r["cost"] for r in rows)}
    return summary, rows

def main():
    from dotenv import load_dotenv
    from .llm import GroqLLM
    from .retrieval import BACKENDS
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", nargs="+", default=["chroma"], choices=list(BACKENDS))
    ap.add_argument("--models", nargs="*", default=["openai/gpt-oss-20b"], help="pass none for retrieval only")
    args = ap.parse_args()
    testset = json.loads((ROOT / "data" / "testset.json").read_text())
    results, details = [], {}
    for name in args.backends:
        retriever = BACKENDS[name]()
        base = {"backend": name, **retrieval_scores(testset, retriever)}
        if not args.models:
            results.append(base)
        for model in args.models:
            summary, rows = answer_scores(testset, retriever, GroqLLM(model))
            results.append({**base, "model": model, **summary})
            details[f"{name}|{model}"] = rows
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "summary.json").write_text(json.dumps(results, indent=2))
    (ROOT / "results" / "details.json").write_text(json.dumps(details, indent=2))
    for r in results:
        print(json.dumps(r))

if __name__ == "__main__":
    main()
