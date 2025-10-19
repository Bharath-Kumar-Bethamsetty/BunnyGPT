# streamlit_app.py
import streamlit as st
from backend.rag import RAGPipeline
from backend.memory import ConversationMemory
from backend.cohere_client import client as cohere_client
import os
from pathlib import Path
import logging
from dotenv import load_dotenv
from streamlit import columns

load_dotenv()

logging.basicConfig(level=logging.INFO)

BUNNY_FAVICON_URL = "Images/fevicon.png"

st.set_page_config(page_title="BunnyGPT", layout="wide", page_icon=BUNNY_FAVICON_URL)

# Sidebar: settings & upload
st.sidebar.title("Settings & Upload")
api_key = os.getenv("COHERE_API_KEY")
if not api_key:
    st.sidebar.error("COHERE_API_KEY not set. Set env var before running.")

# Simple singleton RAG pipeline per Streamlit session state
if "rag" not in st.session_state:
    st.session_state["rag"] = RAGPipeline()
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# Store multiple chats in session state
if "chats" not in st.session_state:
    st.session_state["chats"] = []
if "active_chat" not in st.session_state:
    st.session_state["active_chat"] = 0

rag: RAGPipeline = st.session_state["rag"]
chat_history = st.session_state["chat_history"]

# Use Images/Bot_Image.jpg and Images/User_Image.jpg for avatars
BOT_IMAGE_URL = "Images/BotImg.png"
USER_IMAGE_URL = "Images/UserImg.png"

st.title("BunnyGPT")

# New chat button
if st.button("➕ New Chat"):
    st.session_state["chats"].append(st.session_state["chat_history"])
    st.session_state["chat_history"] = []
    st.session_state["active_chat"] = len(st.session_state["chats"])
    st.rerun()

# Sidebar: show old chats
st.sidebar.markdown("### Previous Chats")
for idx, chat in enumerate(st.session_state["chats"]):
    colA, colB = st.sidebar.columns([4,1])
    label = f"Chat {idx+1} ({len(chat)} msgs)"
    with colA:
        if st.button(label, key=f"chat_{idx}"):
            st.session_state["chat_history"] = chat
            st.session_state["active_chat"] = idx
            st.rerun()
    with colB:
        if st.button("🗑️", key=f"del_{idx}"):
            st.session_state["chats"].pop(idx)
            # If deleting active chat, reset to last
            if st.session_state["active_chat"] == idx:
                st.session_state["chat_history"] = []
                st.session_state["active_chat"] = len(st.session_state["chats"])-1 if st.session_state["chats"] else 0
            st.rerun()

# Chat area
st.subheader("Chat")
convo = st.session_state["chat_history"]
if not convo:
    st.info("No conversation yet. Upload docs and ask questions.")
else:
    for entry in convo:
        role = entry["role"]
        txt = entry["text"]
        if role == "user":
            col1, col2 = st.columns([1.2, 8])
            with col1:
                st.image(USER_IMAGE_URL, width=36)
            with col2:
                st.markdown(f"<div class='chat-user' style='padding:12px 18px;border-radius:0px 18px 18px 18px;max-width:100%;margin-bottom:16px; background:#e3f2fd; color:#222; box-shadow:0 2px 8px #0002; text-align:left;'><span style='font-size:16px;'>{txt}</span></div>", unsafe_allow_html=True)
        else:
            col1, col2 = st.columns([1.2, 8])
            with col1:
                st.image(BOT_IMAGE_URL, width=36)
            with col2:
                st.markdown(f"<div class='chat-bot' style='padding:12px 18px;border-radius:0px 18px 18px 18px;max-width:100%;margin-bottom:16px; background:#fffde7; color:#222; box-shadow:0 2px 8px #0002; text-align:left;'><span style='font-size:16px;'>{txt}</span></div>", unsafe_allow_html=True)

# Chat input form with upload option and improved color contrast
if "clear_input" not in st.session_state:
    st.session_state["clear_input"] = False

with st.form(key="chat_form"):
    col_input, col_upload = st.columns([4,1])
    with col_input:
        user_input = st.text_area("Type your question... (Shift+Enter for new line)", key="input", value="" if st.session_state["clear_input"] else st.session_state.get("input", ""), height=80)
    with col_upload:
        uploaded_file = st.file_uploader("Upload document", type=["txt", "pdf", "md"], key="chat_upload")
    submit = st.form_submit_button("Send")

    if uploaded_file:
        save_uploaded_dir = Path("data/uploads")
        save_uploaded_dir.mkdir(parents=True, exist_ok=True)
        fp = save_uploaded_dir / uploaded_file.name
        bytes_data = uploaded_file.getvalue()
        try:
            text = bytes_data.decode("utf-8")
        except Exception:
            st.warning(f"Could not decode {uploaded_file.name} as UTF-8 text. Convert to .txt first.")
            text = None
        if text:
            fp.write_text(text, encoding="utf-8")
            st.success(f"Saved {uploaded_file.name} to {fp}")
            chunks_count = rag.index_document(text, doc_id=uploaded_file.name)
            st.info(f"Indexed {chunks_count} chunks from {uploaded_file.name}")

    if submit and user_input.strip():
        st.session_state["chat_history"].append({"role": "user", "text": user_input})
        with st.spinner("Retrieving and generating..."):
            answer = rag.generate_answer(user_input, top_k=4, history=st.session_state["chat_history"])
        st.session_state["chat_history"].append({"role": "assistant", "text": answer})
        st.session_state["clear_input"] = True
        st.rerun()
    else:
        st.session_state["clear_input"] = False

# Major dark UI, minor light for cards
st.markdown("""
    <style>
    body, .main, .block-container {background: #181818 !important;}
    .stTextInput>div>div>input {background: #222 !important; color: #fff !important; border-radius: 8px; border: 2px solid #e3f2fd;}
    .stButton>button {background: #222 !important; color: #e3f2fd !important; border-radius: 8px; border: 2px solid #e3f2fd;}
    .stForm {background: #222 !important; border-radius: 16px; padding: 16px;}
    .stMarkdown {font-family: 'Segoe UI', 'Arial', sans-serif;}
    /* Chat cards */
    .chat-user {background:#e3f2fd;color:#222; margin-bottom:16px !important;}
    .chat-bot {background:#fffde7;color:#222; margin-bottom:16px !important;}
    /* Avatar vertical alignment */
    .stImage img {vertical-align: middle !important;}
    </style>
""", unsafe_allow_html=True)
