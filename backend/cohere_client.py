# backend/cohere_client.py
from typing import List, Dict, Any
import os
import logging
import cohere

logger = logging.getLogger(__name__)

# Create client lazily
_co_client = None
def client() -> cohere.Client:
    global _co_client
    if _co_client is None:
        COHERE_API_KEY = os.getenv("COHERE_API_KEY")
        if not COHERE_API_KEY:
            raise RuntimeError("COHERE_API_KEY not set")
        _co_client = cohere.Client(COHERE_API_KEY)
    return _co_client

def embed_texts(texts: List[str], model: str = None) -> List[List[float]]:
    """
    Returns list of embeddings (one per text).
    model: optional, use your preferred Cohere embedding model name if needed.
    """
    co = client()
    kwargs = {}
    if model:
        kwargs["model"] = model
    resp = co.embed(texts=texts, **kwargs)
    return [list(e) for e in resp.embeddings]

def generate_text(prompt: str,
                  model: str = "command-xlarge-nightly",
                  max_tokens: int = 256,
                  temperature: float = 0.2,
                  stop_sequences: list = None) -> str:
    """
    Generate text via Cohere Chat API. You can change model to what your plan supports.
    """
    co = client()
    resp = co.chat(
        message=prompt,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    # cohere chat returns resp.text
    return resp.text.strip()
