# debug_graph.py

from rag_graph import ask_question, show_graph

show_graph()

result = ask_question("What is remote work policy?")

print("\nFINAL ANSWER:\n")
print(result["answer"])
