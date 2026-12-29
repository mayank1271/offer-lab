"""Thin wrapper around Groq that also records latency and token use."""
import os
import time

# USD per 1M tokens (input, output). Prices change: check console.groq.com/docs/models.
PRICES = {"openai/gpt-oss-20b": (0.17, 0.36), "openai/gpt-oss-120b": (0.33, 0.71)}

class GroqLLM:
    def __init__(self, model: str):
        from groq import Groq
        if not os.getenv("GROQ_API_KEY"):
            raise SystemExit("Set GROQ_API_KEY in a .env file (see .env.example).")
        self.model = model
        self.client = Groq(max_retries=5)

    def __call__(self, system: str, user: str) -> dict:
        start = time.perf_counter()
        r = self.client.chat.completions.create(
            model=self.model, temperature=0, max_completion_tokens=1024, reasoning_effort="low",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        in_price, out_price = PRICES.get(self.model, (0, 0))
        return {"text": (r.choices[0].message.content or "").strip(),
                "seconds": time.perf_counter() - start,
                "cost": (r.usage.prompt_tokens * in_price + r.usage.completion_tokens * out_price) / 1e6}
