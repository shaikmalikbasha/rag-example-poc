import streamlit as st

from rag_graph import ask_question

st.set_page_config(
    page_title="Local RAG + LangGraph Observability", page_icon="📚", layout="wide"
)

st.title("📚 RAG Observatory (LangGraph + Local)")

# -----------------------------
# SESSION STATE
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# CHAT HISTORY
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            if "sources" in msg:
                with st.expander("📄 Retrieved Chunks"):
                    for i, doc in enumerate(msg["sources"], 1):
                        st.write(doc.page_content)

            if "trace" in msg:
                with st.expander("🧠 LangGraph Trace"):
                    st.json(msg["trace"])


# -----------------------------
# INPUT
# -----------------------------
question = st.chat_input("Ask something...")

if question:

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Running LangGraph pipeline..."):

            result = ask_question(question)

        st.markdown(result["answer"])

        # SOURCES
        with st.expander("📄 Retrieved Chunks"):
            for doc in result["sources"]:
                st.write(doc.page_content)

        # TRACE PANEL (NEW)
        with st.expander("🧠 LangGraph Execution Trace"):
            st.json(result["trace"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "trace": result["trace"],
        }
    )
