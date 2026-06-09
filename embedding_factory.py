# embedding_factory.py

from langchain_ollama import OllamaEmbeddings


def get_embeddings(model: str = "bge-large"):
    return OllamaEmbeddings(model=model)
