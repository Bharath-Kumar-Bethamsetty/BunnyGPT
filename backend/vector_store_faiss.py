# backend/vector_store_faiss.py
from typing import List, Dict, Any, Tuple
import numpy as np
import faiss
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class FaissVectorStore:
    """
    Simple FAISS-based vector store with metadata + text lists.
    """
    def __init__(self, dim: int = None):
        self.index = None
        self.dim = dim
        self.texts: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []

    def add(self, embeddings: List[List[float]], texts: List[str], metadatas: List[Dict[str, Any]] = None):
        embs = np.array(embeddings).astype("float32")
        if self.index is None:
            self.dim = embs.shape[1]
            self.index = faiss.IndexFlatL2(self.dim)
        self.index.add(embs)
        self.texts.extend(texts)
        self.metadatas.extend(metadatas or [{} for _ in texts])
        logger.info("Added %d vectors to FAISS index", len(texts))

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Tuple[int, float]]:
        if self.index is None or self.index.ntotal == 0:
            return []
        q = np.array([query_embedding]).astype("float32")
        distances, indices = self.index.search(q, top_k)
        return [(int(idx), float(-dist)) for idx, dist in zip(indices[0], distances[0]) if idx != -1]

    def get_document(self, idx: int) -> Dict[str, Any]:
        return {
            "text": self.texts[idx],
            "metadata": self.metadatas[idx]
        }

    def save(self, base_path: str):
        p = Path(base_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p.with_suffix(".faiss")))
        with open(p.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
            json.dump({"texts": self.texts, "metadatas": self.metadatas}, f, indent=2, ensure_ascii=False)

    def load(self, base_path: str):
        p = Path(base_path)
        index_file = p.with_suffix(".faiss")
        meta_file = p.with_suffix(".meta.json")
        if index_file.exists():
            self.index = faiss.read_index(str(index_file))
        if meta_file.exists():
            data = json.loads(meta_file.read_text())
            self.texts = data.get("texts", [])
            self.metadatas = data.get("metadatas", [])
