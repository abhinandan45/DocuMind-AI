import os
from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

load_dotenv()
llm = Groq(api_key=os.getenv("GROQ_API_KEY"))

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = QdrantClient(path="qdrant_storage")
prefix = "Represent this sentence for searching relevant passages: "


def retrieve(question, k=3):
    q = model.encode([prefix + question], normalize_embeddings=True)[0]
    res = client.query_points("documind", query=q.tolist(), limit=k).points
    return [r.payload for r in res]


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
    question = "Who sis pm of india"
    chunks = retrieve(question)
    prompt = build_prompt(question, chunks)
    print(ask_llm(prompt))
    client.close()