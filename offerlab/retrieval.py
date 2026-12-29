"""Two interchangeable retrievers over the offer files: ChromaDB and LlamaIndex."""
from pathlib import Path

OFFER_DIR = Path(__file__).resolve().parent.parent / "data" / "offers"
EMBED_MODEL = "all-MiniLM-L6-v2"

def load_offers() -> dict:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(OFFER_DIR.glob("*.md"))}

class ChromaRetriever:
    def __init__(self, embedding_function=None):
        import chromadb
        from chromadb.utils import embedding_functions
        ef = embedding_function or embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
        self.col = chromadb.EphemeralClient().get_or_create_collection(
            "offers", embedding_function=ef, metadata={"hnsw:space": "cosine"})
        offers = load_offers()
        self.col.upsert(ids=list(offers), documents=list(offers.values()))

    def search(self, query: str, k: int = 3) -> list:
        res = self.col.query(query_texts=[query], n_results=k)
        return list(zip(res["ids"][0], res["documents"][0]))

class LlamaIndexRetriever:
    def __init__(self, embed_model=None):
        from llama_index.core import Document, VectorStoreIndex
        if embed_model is None:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
            embed_model = HuggingFaceEmbedding(model_name=f"sentence-transformers/{EMBED_MODEL}")
        docs = [Document(text=t, doc_id=i, metadata={"offer_id": i}) for i, t in load_offers().items()]
        self.index = VectorStoreIndex.from_documents(docs, embed_model=embed_model)

    def search(self, query: str, k: int = 3) -> list:
        nodes = self.index.as_retriever(similarity_top_k=k).retrieve(query)
        return [(n.metadata["offer_id"], n.get_content()) for n in nodes]

BACKENDS = {"chroma": ChromaRetriever, "llamaindex": LlamaIndexRetriever}
