# Offer Lab

A small retrieval assistant that answers questions about card offers and recommends one to a customer.
All offers and customers are made up.

## What is in it
- Retrieval with ChromaDB and with LlamaIndex, using the same embedding model
- 30-question test set: 24 answerable, 6 that should be refused
- Metrics: hit@1, hit@3, MRR, answer accuracy, refusal accuracy, latency, cost
- Guards: personal details masked, marketing consent checked, invented offer IDs blocked

## Run it
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env             # then paste your Groq key into .env
    python -m pytest -q
    python -m offerlab.evaluate --backends chroma llamaindex --models
    python -m offerlab.evaluate --backends chroma llamaindex --models openai/gpt-oss-20b openai/gpt-oss-120b
    python -m offerlab.cli ask "What is the cap on dining cashback?"
    python -m offerlab.cli recommend C1

## Results
Fill this in from results/summary.json after your own run.

## Limits
- Eight short documents, so retrieval scores will look better than on real data
- Answers are scored by matching key facts, so read results/details.json for wrong passes
- The masking covers only emails, Indian mobile numbers and card-like numbers
