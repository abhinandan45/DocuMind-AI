import json
import time
from src.rag_answer import hybrid_retrieve, rerank, client

tests = json.load(open("evaluation/test_set.json", encoding="utf-8"))


def is_hit(chunks, t):
    return any(c["file"] == t["file"] and c["page"] in t["pages"] for c in chunks)


for k in (15, 20):
    hits = 0
    start = time.time()
    for t in tests:
        if is_hit(rerank(t["q"], hybrid_retrieve(t["q"], k=k)), t):
            hits += 1
        else:
            print(f"  MISS [k={k}]:", t["q"])
    per_q = (time.time() - start) / len(tests)
    print(f"rerank({k}): {hits}/{len(tests)} = {hits/len(tests):.2f} | {per_q:.1f} sec/question\n")

client.close()