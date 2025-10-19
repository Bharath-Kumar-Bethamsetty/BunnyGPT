# backend/embeddings_store.py
from typing import List, Dict, Any, Tuple
import numpy as np
import os
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    if np.all(a == 0) or np.all(b == 0):
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

class InMemoryVectorStore:
    """
    Very small, dependency-free vector store using numpy + brute-force cosine similarity.
    Stores:
      - embeddings: numpy.ndarray (n x d)
      - metadatas: list[dict]
      - texts: list[str] (the chunk text)
    """
    def __init__(self):
        self.embeddings = None  # np.ndarray shape (n, d)
        self.metadatas: List[Dict[str, Any]] = []
        self.texts: List[str] = []

    def add(self, embeddings: List[List[float]], texts: List[str], metadatas: List[Dict[str, Any]] = None):
        arr = np.array(embeddings, dtype=np.float32)
        if self.embeddings is None:
            self.embeddings = arr
        else:
            self.embeddings = np.vstack([self.embeddings, arr])
        self.texts.extend(texts)
        self.metadatas.extend(metadatas or [{} for _ in texts])

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Tuple[int, float]]:
        """
        Returns list of (index, score) sorted by descending similarity.
        """
        if self.embeddings is None or len(self.embeddings) == 0:
            return []
        q = np.array(query_embedding, dtype=np.float32)
        # compute cosine similarity with each stored vector
        dots = self.embeddings @ q
        norms = np.linalg.norm(self.embeddings, axis=1) * (np.linalg.norm(q) + 1e-12)
        sims = dots / norms
        # handle NaNs
        sims = np.nan_to_num(sims)
        top_idx = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in top_idx]

    def get_document(self, index: int) -> Dict[str, Any]:
        return {
            "text": self.texts[index],
            "metadata": self.metadatas[index]
        }

    def save(self, path: str):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p.with_suffix(".embeddings.npy"), self.embeddings if self.embeddings is not None else np.array([]))
        with open(p.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
            json.dump({"texts": self.texts, "metadatas": self.metadatas}, f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        p = Path(path)
        emb_path = p.with_suffix(".embeddings.npy")
        meta_path = p.with_suffix(".meta.json")
        if emb_path.exists():
            arr = np.load(emb_path)
            self.embeddings = arr if arr.size else None
        if meta_path.exists():
            d = json.loads(meta_path.read_text(encoding="utf-8"))
            self.texts = d.get("texts", [])
            self.metadatas = d.get("metadatas", [])
