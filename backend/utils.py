# backend/utils.py
from typing import List
import re

def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
    """
    Chunk by characters with overlap. Simple and robust across formats.
    chunk_size and overlap are in characters (not tokens).
    """
    text = clean_text(text)
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks
