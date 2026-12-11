import json
import time
from sentence_transformers import CrossEncoder
from src.rag_answer import hybrid_retrieve, client

tests = json.load(open("evaluation/test_set.json", encoding="utf-8"))
small = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
big = CrossEncoder("BAAI/bge-reranker-base")


def rr(model, q, chunks, n):
    scores = model.predict([(q, c["text"]) for c in chunks])
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for s, c in ranked[:n]]


def cascade(q):
    pool = hybrid_retrieve(q, k=30)
    return rr(big, q, rr(small, q, pool, 10), 3)


def is_hit(chunks, t):
    return any(c["file"] == t["file"] and c["page"] in t["pages"] for c in chunks)


hits, start = 0, time.time()
for t in tests:
    if is_hit(cascade(t["q"]), t):
        hits += 1
    else:
        print("  MISS:", t["q"])
per_q = (time.time() - start) / len(tests)
print(f"cascade: {hits}/{len(tests)} = {hits/len(tests):.2f} | {per_q:.1f} sec/question")

print("\nRewritten employees query:")
print([(c["file"], c["page"]) for c in cascade("Infosys employee count")])
client.close()