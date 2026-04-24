import os

import streamlit as st
import requests

# --- Configuration ---
API_URL = os.getenv("DOCBOT_API_URL", "http://127.0.0.1:8000/api/v1/chat")
st.set_page_config(page_title="Research PDF RAG Assistant", page_icon="🤖")


def render_sources(sources: list[dict]) -> None:
    """Render retrieved document citations returned by the API."""
    if not sources:
        return

    with st.expander("Sources"):
        for source in sources:
            name = source.get("source") or "Unknown source"
            page = source.get("page")
            label = f"{name}, page {page}" if page else name
            snippet = source.get("snippet") or ""
            st.markdown(f"- **{label}**: {snippet}")

# --- UI Layout ---
st.title("🤖 GenAI Research Assistant")
st.caption("Powered by RAG, Qwen 2.5, and FastAPI")

# --- Session State (Memory) ---
# This keeps the chat history visible even after the script re-runs
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Display Chat History ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources", []))

# --- Chat Input & Logic ---
if prompt := st.chat_input("Ask a question about your documents..."):
    
    # 1. Display user message immediately
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. Call the API (The "Thinking" part)
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("Thinking...")
        
        try:
            response = requests.post(API_URL, json={"question": prompt}, timeout=60)
            
            if response.status_code == 200:
                payload = response.json()
                answer = payload.get("answer", "No answer found.")
                sources = payload.get("sources", [])
                message_placeholder.markdown(answer)
                render_sources(sources)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            else:
                error_msg = f"Error {response.status_code}: {response.text}"
                message_placeholder.error(error_msg)
                
        except requests.exceptions.ConnectionError:
            message_placeholder.error("❌ Could not connect to the backend. Is FastAPI running?")
        except requests.exceptions.Timeout:
            message_placeholder.error("The backend request timed out. Try again or reduce the document set.")
