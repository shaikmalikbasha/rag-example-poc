# app.py

import streamlit as st

from rag_graph import ask_question

st.set_page_config(page_title="Local RAG Chat", page_icon="📚", layout="centered")

st.title("📚 Local RAG Chat")

# -----------------------------
# Session State (Chat Memory)
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# Render Chat History
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show sources only for assistant messages
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("📄 Retrieved Chunks"):
                for i, doc in enumerate(msg["sources"], 1):
                    st.markdown(f"**Chunk {i}**")
                    st.write(doc.page_content)

# -----------------------------
# Chat Input (Bottom)
# -----------------------------
question = st.chat_input("Ask something about your documents...")

if question:
    # 1. Store & show user message
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    # 2. Get RAG response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = ask_question(question)

        answer = result["answer"]
        sources = result.get("sources", [])

        st.markdown(answer)

        # Optional sources
        with st.expander("📄 Retrieved Chunks"):
            for i, doc in enumerate(sources, 1):
                st.markdown(f"**Chunk {i}**")
                st.write(doc.page_content)

    # 3. Save assistant response
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
