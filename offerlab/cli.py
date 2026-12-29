"""python -m offerlab.cli ask "question"   |   python -m offerlab.cli recommend C1"""
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from .assistant import answer, recommend
from .llm import GroqLLM
from .retrieval import ChromaRetriever

def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("ask", "recommend"):
        raise SystemExit(__doc__)
    load_dotenv()
    command, value = sys.argv[1], sys.argv[2]
    if command == "recommend":
        path = Path(__file__).resolve().parent.parent / "data" / "customers.json"
        customer = next((c for c in json.loads(path.read_text()) if c["id"] == value), None)
        if customer is None:
            raise SystemExit("Unknown customer ID")
        print(recommend(customer, ChromaRetriever(), GroqLLM("openai/gpt-oss-20b"))["text"])
    else:
        print(answer(value, ChromaRetriever(), GroqLLM("openai/gpt-oss-20b"))["text"])

if __name__ == "__main__":
    main()
