# rag_graph.py (OBSERVABLE VERSION)

import time
from typing import Any, List, TypedDict

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph

from embedding_factory import get_embeddings
from llm_factory import get_llm


# -----------------------------
# STATE (with tracing fields)
# -----------------------------
class RAGState(TypedDict):
    question: str
    docs: List
    context: str
    answer: str
    trace: List[Any]


# -----------------------------
# INIT
# -----------------------------
embeddings = get_embeddings()

vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

llm = get_llm()


prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant.

Context:
{context}

Question:
{question}
""")


# -----------------------------
# TRACE HELPER
# -----------------------------
def add_trace(state, node, meta):
    trace = state.get("trace", [])
    trace.append({"node": node, "meta": meta})
    return trace


# -----------------------------
# NODE 1: RETRIEVE
# -----------------------------
def retrieve(state: RAGState):
    start = time.time()

    print("\n🔎 RETRIEVE NODE")

    docs = retriever.invoke(state["question"])

    duration = round(time.time() - start, 3)

    print(f"Docs: {len(docs)} | Time: {duration}s")

    return {
        "docs": docs,
        "trace": add_trace(state, "retrieve", {"docs": len(docs), "time": duration}),
    }


# -----------------------------
# NODE 2: CONTEXT BUILD
# -----------------------------
def build_context(state: RAGState):
    start = time.time()

    print("\n🧱 CONTEXT NODE")

    context = "\n\n".join(d.page_content for d in state["docs"])

    duration = round(time.time() - start, 3)

    print(f"Context chars: {len(context)} | Time: {duration}s")

    return {
        "context": context,
        "trace": add_trace(
            state, "build_context", {"context_size": len(context), "time": duration}
        ),
    }


# -----------------------------
# NODE 3: GENERATE
# -----------------------------
def generate(state: RAGState):
    start = time.time()

    print("\n🤖 GENERATE NODE")

    chain = prompt | llm

    response = chain.invoke(
        {"context": state["context"], "question": state["question"]}
    )

    duration = round(time.time() - start, 3)

    print(f"Answer length: {len(response.content)} | Time: {duration}s")

    return {
        "answer": response.content,
        "trace": add_trace(
            state, "generate", {"answer_len": len(response.content), "time": duration}
        ),
    }


# -----------------------------
# GRAPH
# -----------------------------
graph = StateGraph(RAGState)

graph.add_node("retrieve", retrieve)
graph.add_node("build_context", build_context)
graph.add_node("generate", generate)

graph.set_entry_point("retrieve")

graph.add_edge("retrieve", "build_context")
graph.add_edge("build_context", "generate")
graph.add_edge("generate", END)

rag_app = graph.compile()


# -----------------------------
# PUBLIC API
# -----------------------------
def ask_question(question: str):

    result = rag_app.invoke({"question": question, "trace": []})

    return {
        "answer": result["answer"],
        "sources": result["docs"],
        "trace": result["trace"],
    }


# -----------------------------
# STREAM DEBUG (OPTIONAL)
# -----------------------------
def stream_question(question: str):
    for event in rag_app.stream({"question": question, "trace": []}):
        print(event)
