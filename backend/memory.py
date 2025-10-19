# backend/memory.py
from typing import List, Dict, Any
from pathlib import Path
import json
import uuid
import time

CONVERSATIONS_DIR = Path("data/conversations")
CONVERSATIONS_DIR.mkdir(parents=True, exist_ok=True)

class ConversationMemory:
    def __init__(self, convo_id: str = None):
        self.convo_id = convo_id or str(uuid.uuid4())
        self.path = CONVERSATIONS_DIR / f"{self.convo_id}.json"
        self.history: List[Dict[str, Any]] = []
        # load if exists
        if self.path.exists():
            self._load()

    def add_message(self, role: str, text: str):
        entry = {
            "role": role,
            "text": text,
            "ts": time.time()
        }
        self.history.append(entry)
        self._persist()

    def _persist(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"convo_id": self.convo_id, "history": self.history}, f, ensure_ascii=False, indent=2)

    def _load(self):
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.history = data.get("history", [])

    def clear(self):
        self.history = []
        if self.path.exists():
            self.path.unlink()
        # keep convo id the same, recreate file on next persist
