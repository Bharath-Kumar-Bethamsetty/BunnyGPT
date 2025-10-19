# backend/rag.py
from typing import List, Dict, Any

from backend.vector_store_faiss import FaissVectorStore
from .cohere_client import embed_texts, generate_text
from .embeddings_store import InMemoryVectorStore
from .utils import chunk_text
import logging
import os

logger = logging.getLogger(__name__)

class RAGPipeline:
    def __init__(self, embedding_model: str = None, gen_model: str = "command-xlarge-nightly"):
        self.store = FaissVectorStore()
        self.embedding_model = embedding_model
        self.gen_model = gen_model

    def index_document(self, doc_text: str, doc_id: str = None, chunk_size: int = 800, overlap: int = 200):
        chunks = chunk_text(doc_text, chunk_size=chunk_size, overlap=overlap)
        embeddings = embed_texts(chunks, model=self.embedding_model)
        metadatas = [{"doc_id": doc_id or "doc", "chunk_index": i} for i in range(len(chunks))]
        self.store.add(embeddings=embeddings, texts=chunks, metadatas=metadatas)
        logger.info("Indexed %d chunks from doc_id=%s", len(chunks), doc_id)
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 5):
        q_emb = embed_texts([query], model=self.embedding_model)[0]
        hits = self.store.search(q_emb, top_k=top_k)
        results = []
        for idx, score in hits:
            item = self.store.get_document(idx)
            results.append({"text": item["text"], "metadata": item["metadata"], "score": score})
        return results

    def generate_answer(self, query: str, top_k: int = 4, max_tokens: int = 256, temperature: float = 0.2, history: list = None) -> str:
        # Retrieve
        ctxs = self.retrieve(query, top_k=top_k)
        context_text = "\n\n---\n\n".join([f"[score={c['score']:.3f}] {c['text']}" for c in ctxs])
        # Format history for prompt
        history_str = ""
        if history:
            for entry in history:
                role = entry.get("role", "user")
                txt = entry.get("text", "")
                history_str += f"{role.capitalize()}: {txt}\n"
        prompt = (
            "You are an AI assistant. Use the provided context and chat history to answer the user's question. "
            "If the answer is not in the context, be honest and say you don't know or provide a general answer.\n\n"
            f"CONTEXT:\n{context_text}\n\n"
            f"CHAT HISTORY:\n{history_str}\n"
            f"QUESTION: {query}\n\n"
            "Answer concisely and clearly:"
        )
        resp = generate_text(prompt=prompt, model=self.gen_model, max_tokens=max_tokens, temperature=temperature)
        return resp
