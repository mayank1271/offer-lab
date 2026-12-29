"""Answer offer questions and recommend offers, with basic responsible-AI guards."""
import re
from .privacy import redact

NOT_FOUND = "NOT_FOUND"
ANSWER_PROMPT = (
    "You answer questions about card offers. Use only the offers provided. "
    f"If they do not contain the answer, reply with exactly {NOT_FOUND}. "
    "Answer in one or two sentences and end with the offer ID in brackets.")
RECOMMEND_PROMPT = (
    "Pick the single offer that best fits the customer's interests, using only the offers provided. "
    f"Reply as 'OFFER_ID: one sentence reason'. If none fits, reply {NOT_FOUND}.")

def _context(hits):
    return "\n\n".join(text for _, text in hits)

def answer(question, retriever, llm, k=3):
    safe = redact(question)
    hits = retriever.search(safe, k)
    out = llm(ANSWER_PROMPT, f"Offers:\n{_context(hits)}\n\nQuestion: {safe}")
    out["retrieved"] = [i for i, _ in hits]
    return out

def recommend(customer, retriever, llm, k=3):
    # Consent first, and only stated interests are used: no age, gender or other personal traits.
    if not customer.get("marketing_consent"):
        return {"offer": None, "text": "No recommendation: customer has not consented to marketing."}
    query = redact(", ".join(customer["interests"]))
    hits = retriever.search(query, k)
    out = llm(RECOMMEND_PROMPT, f"Offers:\n{_context(hits)}\n\nInterests: {query}")
    found = re.search(r"OFF\d+", out["text"])
    allowed = {i for i, _ in hits}
    out["offer"] = found.group() if found and found.group() in allowed else None
    if out["offer"] is None:
        out["text"] = "No suitable offer."  # blocks invented offer IDs
    return out
