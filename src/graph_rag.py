from src.rag_answer import hybrid_retrieve, rerank, ask_llm, client

def grade(question, chunks):
    context = "\n\n".join(c["text"] for c in chunks)
    prompt = (
        "You are a strict grader. Does the CONTEXT contain the information "
        "needed to answer the QUESTION? Reply with only one word: YES or NO.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}"
    )
    return ask_llm(prompt).strip().upper().startswith("YES")


def rewrite(question):
    prompt = (
        "Rewrite this question as a short search query for a document search engine. "
        "Remove dates and filler words, keep the key nouns. "
        "Reply with only the query.\n\n"
        f"QUESTION: {question}"
    )
    return ask_llm(prompt).strip()


if __name__ == "__main__":
    q = "How many employees did Infosys have on March 31, 2026?"

    chunks = rerank(q, hybrid_retrieve(q, k=10))
    print("Grade 1:", grade(q, chunks))

    new_q = rewrite(q)
    print("Rewritten:", new_q)

    chunks2 = rerank(new_q, hybrid_retrieve(new_q, k=10))
    print("Grade 2:", grade(q, chunks2))

    client.close()