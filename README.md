# 📚 Local RAG with LangChain + Ollama + Streamlit

A simple **Retrieval-Augmented Generation (RAG)** system running fully locally using:

- 🦙 Ollama (local LLMs)
- 🧠 LangChain (orchestration)
- 📦 ChromaDB (vector database)
- 🧾 Streamlit (UI)

---

## 🚀 Features

- Chat with your own documents (TXT/PDF-ready)
- Fully local (no OpenAI required)
- Swappable LLMs (Ollama now → OpenAI later)
- Embedding-based semantic search
- Simple Streamlit chat UI
- Clean factory-based architecture

---

## 🧱 Architecture

---

## 🚀 Getting Started

### Prerequisites

Make sure the following are installed:

- Python 3.10+
- Ollama

Install Ollama from: https://ollama.com

Pull a local model (example: Llama 3):

```bash
ollama pull llama3
```

### Clone the Repository

```bash
git clone https://github.com/shaikmalikbasha/rag-example-poc.git
cd rag-example-poc
```

### Create Virtual Environment

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### Linux / macOS

```bash
python -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Ingest Documents

Place your documents inside the `data/` folder and run:

```bash
python ingest.py
```

This will create embeddings and store them in the local ChromaDB vector store.

### Run the Application

```bash
streamlit run app.py
```

Open the Streamlit URL shown in the terminal (usually `http://localhost:8501`).

## 📂 Project Structure

```text
rag-example-poc/
├── data/                # Source documents
├── app.py               # Streamlit UI
├── ingest.py            # Document ingestion
├── rag.py               # RAG logic
├── rag_chain.py         # LangChain chain
├── rag_graph.py         # LangGraph workflow
├── llm_factory.py       # LLM provider factory
├── embedding_factory.py # Embedding provider factory
└── requirements.txt
```

## 💬 Usage

1. Add documents to the `data/` folder.
2. Run the ingestion step:
   ```bash
   python ingest.py
   ```
3. Start the Streamlit application:
   ```bash
   streamlit run app.py
   ```
4. Open the application in your browser.
5. Ask questions about your documents.
6. The system retrieves relevant context and generates answers using Ollama.
