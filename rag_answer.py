import os
from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder

load_dotenv()
llm = Groq(api_key=os.getenv("GROQ_API_KEY"))

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("BAAI/bge-reranker-base")
client = QdrantClient(path="qdrant_storage")
prefix = "Represent this sentence for searching relevant passages: "


def retrieve(question, k=10):
    q = model.encode([prefix + question], normalize_embeddings=True)[0]
    res = client.query_points("documind", query=q.tolist(), limit=k).points
    return [r.payload for r in res]


def rerank(question, chunks, top_n=3):
    pairs = [(question, c["text"]) for c in chunks]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for s, c in ranked[:top_n]]


def build_prompt(question, chunks):
    context = ""
    for c in chunks:
        context += f"[{c['file']}, Page {c['page']}]\n{c['text']}\n\n"
    return (
        "Answer ONLY using the context below. "
        "If the answer is not in the context, say: 'Not found in the documents.' "
        "After each point, cite the source like [Source: file, Page N].\n\n"
        f"CONTEXT:\n{context}\nQUESTION: {question}"
    )


def ask_llm(prompt):
    r = llm.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return r.choices[0].message.content


if __name__ == "__main__":
    while True:
        question = input("\nSawal (band karne ke liye q): ")
        if question.strip().lower() == "q":
            break
        chunks = retrieve(question, k=10)
        chunks = rerank(question, chunks)
        print("\nMile chunks:")
        for c in chunks:
            print(" -", c["file"], "page", c["page"])
        print("\nJawab:")
        print(ask_llm(build_prompt(question, chunks)))
    client.close()