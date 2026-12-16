import json
import time
from src.rag_answer import retrieve, hybrid_retrieve, rerank, client

tests = json.load(open("evaluation/test_set.json", encoding="utf-8"))


def is_hit(chunks, t):
    return any(c["file"] == t["file"] and c["page"] in t["pages"] for c in chunks)


setups = {
    "dense": lambda q: retrieve(q, k=3),
    "hybrid": lambda q: hybrid_retrieve(q, k=3),
    "hybrid+rerank(30)": lambda q: rerank(q, hybrid_retrieve(q, k=30)),
}

for name, fn in setups.items():
    hits = 0
    start = time.time()
    for t in tests:
        if is_hit(fn(t["q"]), t):
            hits += 1
        else:
            print(f"  MISS [{name}]:", t["q"])
    per_q = (time.time() - start) / len(tests)
    print(f"{name}: {hits}/{len(tests)} = {hits/len(tests):.2f} | {per_q:.1f} sec/question\n")

client.close()