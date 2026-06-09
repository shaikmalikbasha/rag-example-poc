# rag.py

from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = db.as_retriever()

llm = ChatOllama(
    model="llama3.2"
)

question = "How many remote days are allowed?"

docs = retriever.invoke(question)

context = "\n".join([d.page_content for d in docs])

prompt = f"""
Answer only using the context.

Context:
{context}

Question:
{question}
"""

response = llm.invoke(prompt)

print(response.content)