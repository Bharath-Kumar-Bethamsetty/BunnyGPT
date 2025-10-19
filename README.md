# BunnyGPT

A simple local RAG-powered chat assistant using Cohere for embeddings and generation.

Project layout:

BunnyGPT/
├─ .gitignore
├─ README.md
├─ requirements.txt
├─ streamlit_app.py           # main frontend
├─ backend/
│  ├─ __init__.py
│  ├─ cohere_client.py        # thin wrapper for Cohere API usage
│  ├─ embeddings_store.py     # in-memory vector store + search
│  ├─ rag.py                  # RAG pipeline: chunking, indexing, retrieve+generate
│  ├─ memory.py               # chat memory (persist to JSON)
│  └─ utils.py               # small helpers (text cleaning, chunking)
├─ data/
│  ├─ uploads/                # uploaded documents saved here
│  └─ conversations/          # persisted conversation JSON files
└─ assets/
   └─ example_docs/           # optional sample docs

Setup

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

Run

streamlit run streamlit_app.py
