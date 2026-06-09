# ingest.py
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from embedding_factory import get_embeddings

DATA_DIR = Path("data")
DB_DIR = "chroma_db"


def load_documents():

    docs = []

    for file in DATA_DIR.glob("*.txt"):
        loader = TextLoader(str(file))
        docs.extend(loader.load())

    return docs


def main():

    docs = load_documents()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )

    chunks = splitter.split_documents(docs)

    embeddings = get_embeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
    )
    print(vectorstore)

    print(f"Indexed {len(chunks)} chunks")


if __name__ == "__main__":
    main()
