import os
import re
from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

load_dotenv()
llm = Groq(api_key=os.getenv("GROQ_API_KEY"))

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
small_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
reranker = CrossEncoder("BAAI/bge-reranker-base")
client = QdrantClient(path="qdrant_storage")
prefix = "Represent this sentence for searching relevant passages: "


# ---------- BM25 index (startup pe ek baar) ----------
def tokenize(text):
    return re.findall(r"\w+", text.lower())


all_payloads = []
offset = None
while True:
    points, offset = client.scroll("documind", limit=500, offset=offset, with_payload=True)
    all_payloads += [p.payload for p in points]
    if offset is None:
        break

bm25 = BM25Okapi([tokenize(c["text"]) for c in all_payloads])


# ---------- Retrieval ----------
def retrieve(question, k=20):
    q = model.encode([prefix + question], normalize_embeddings=True)[0]
    res = client.query_points("documind", query=q.tolist(), limit=k).points
    return [r.payload for r in res]


def hybrid_retrieve(question, k=10):
    dense = retrieve(question, k=20)

    scores = bm25.get_scores(tokenize(question))
    top = scores.argsort()[::-1][:20]
    sparse = [all_payloads[i] for i in top]

    fused = {}
    for ranked in (dense, sparse):
        for rank, c in enumerate(ranked):
            entry = fused.setdefault(c["text"], [0, c])
            entry[0] += 1 / (60 + rank)

    best = sorted(fused.values(), key=lambda x: x[0], reverse=True)
    return [c for s, c in best[:k]]


def _rr(rr_model, question, chunks, n):
    scores = rr_model.predict([(question, c["text"]) for c in chunks])
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for s, c in ranked[:n]]


def rerank(question, chunks, top_n=3):
    if len(chunks) > 10:
        chunks = _rr(small_reranker, question, chunks, 10)
    return _rr(reranker, question, chunks, top_n)


# ---------- Answer ----------
def build_prompt(question, chunks):
    context = ""
    for c in chunks:
        context += f"[{c['file']}, Page {c['page']}]\n{c['text']}\n\n"
    return (
        "Answer ONLY using the context below. "
        "If the answer is not in the context, say: 'Not found in the documents.' "
        "Do not expand abbreviations unless the context does. "
        "Write numbers exactly as they appear in the context. "
        "After each point, cite the source EXACTLY like [Source: file_name.pdf, Page N], "
        "using the file name shown in the context.\n\n"
        f"CONTEXT:\n{context}\nQUESTION: {question}"
    )


def ask_llm(prompt):
    r = llm.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return r.choices[0].message.content

def ask_llm_stream(prompt):
    stream = llm.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices:
            piece = chunk.choices[0].delta.content
            if piece:
                yield piece


if __name__ == "__main__":
    while True:
        question = input("\nSawal (band karne ke liye q): ")
        if question.strip().lower() == "q":
            break
        chunks = rerank(question, hybrid_retrieve(question, k=30))
        print("\nMile chunks:")
        for c in chunks:
            print(" -", c["file"], "page", c["page"])
        print("\nJawab:")
        print(ask_llm(build_prompt(question, chunks)))
    client.close()