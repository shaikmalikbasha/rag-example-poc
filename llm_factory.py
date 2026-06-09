# llm_factory.py

from langchain_ollama import ChatOllama


def get_llm(
    model: str = "llama3:8b-instruct-q2_K",
    temperature: float = 0.0,
):
    """
    Returns a LangChain chat model.

    Later you can replace ChatOllama with:
    - ChatOpenAI
    - ChatAnthropic
    - ChatGoogleGenerativeAI

    without changing the rest of the app.
    """

    return ChatOllama(
        model=model,
        temperature=temperature,
    )
