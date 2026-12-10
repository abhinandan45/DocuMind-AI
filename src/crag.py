from typing import TypedDict
from langgraph.graph import StateGraph, END
from src.rag_answer import hybrid_retrieve, rerank, ask_llm, build_prompt, client
from src.graph_rag import grade, rewrite


class State(TypedDict):
    question: str
    query: str
    chunks: list
    relevant: bool
    tries: int
    answer: str


def retrieve_node(state):
    q = state["query"]
    return {"chunks": rerank(q, hybrid_retrieve(q, k=10))}


def grade_node(state):
    return {"relevant": grade(state["question"], state["chunks"])}


def rewrite_node(state):
    return {"query": rewrite(state["question"]), "tries": state["tries"] + 1}


def generate_node(state):
    prompt = build_prompt(state["question"], state["chunks"])
    return {"answer": ask_llm(prompt)}


def decide(state):
    if state["relevant"] or state["tries"] >= 2:
        return "generate"
    return "rewrite"


g = StateGraph(State)
g.add_node("retrieve", retrieve_node)
g.add_node("grade", grade_node)
g.add_node("rewrite", rewrite_node)
g.add_node("generate", generate_node)

g.set_entry_point("retrieve")
g.add_edge("retrieve", "grade")
g.add_conditional_edges("grade", decide, {"generate": "generate", "rewrite": "rewrite"})
g.add_edge("rewrite", "retrieve")
g.add_edge("generate", END)

app = g.compile()


def ask(question):
    return app.invoke({
        "question": question, "query": question,
        "chunks": [], "relevant": False, "tries": 0, "answer": "",
    })


if __name__ == "__main__":
    for q in [
        "How many employees did Infosys have on March 31, 2026?",
        "What is the capital of France?",
    ]:
        r = ask(q)
        print("\nSAWAL:", q)
        print("Rewrites:", r["tries"], "| final query:", r["query"])
        print("Pages:", [(c["file"], c["page"]) for c in r["chunks"]])
        print("JAWAB:", r["answer"])
    client.close()
    