import json
import time
from sentence_transformers import CrossEncoder
from src.rag_answer import hybrid_retrieve, client

tests = json.load(open("evaluation/test_set.json", encoding="utf-8"))
small = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank_small(q, chunks, top_n=3):
    scores = small.predict([(q, c["text"]) for c in chunks])
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for s, c in ranked[:top_n]]


def is_hit(chunks, t):
    return any(c["file"] == t["file"] and c["page"] in t["pages"] for c in chunks)


hits, start = 0, time.time()
for t in tests:
    if is_hit(rerank_small(t["q"], hybrid_retrieve(t["q"], k=30)), t):
        hits += 1
    else:
        print("  MISS:", t["q"])
per_q = (time.time() - start) / len(tests)
print(f"small reranker (30): {hits}/{len(tests)} = {hits/len(tests):.2f} | {per_q:.1f} sec/question")
client.close()