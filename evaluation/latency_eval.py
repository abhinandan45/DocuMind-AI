import json
import time
from src.rag_answer import hybrid_retrieve, small_reranker, reranker, ask_llm, build_prompt, client
from src.graph_rag import grade

tests = json.load(open("evaluation/test_set.json", encoding="utf-8"))


def ranked(model, q, chunks):
    scores = model.predict([(q, c["text"]) for c in chunks])
    return [c for s, c in sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)]


def is_hit(chunks, t):
    return any(c["file"] == t["file"] and c["page"] in t["pages"] for c in chunks)


# warm-up, taaki model load ka time na gine
w = hybrid_retrieve("warm up", k=30)
ranked(small_reranker, "warm up", w)
ranked(reranker, "warm up", w[:10])

# Part 1: ek sawal mein time kahan jaata hai
q = "How many employees does Infosys have?"
t0 = time.time(); pool = hybrid_retrieve(q, k=30); t1 = time.time()
top10 = ranked(small_reranker, q, pool)[:10]; t2 = time.time()
top3 = ranked(reranker, q, top10)[:3]; t3 = time.time()
grade(q, top3); t4 = time.time()
ask_llm(build_prompt(q, top3)); t5 = time.time()
print("hybrid search      :", round(t1 - t0, 1), "sec")
print("small rerank (30)  :", round(t2 - t1, 1), "sec")
print("big rerank (10)    :", round(t3 - t2, 1), "sec")
print("grader LLM call    :", round(t4 - t3, 1), "sec")
print("answer LLM call    :", round(t5 - t4, 1), "sec")

# Part 2: bade reranker ko kitne chunks dein
cache = []
for t in tests:
    cache.append((t, ranked(small_reranker, t["q"], hybrid_retrieve(t["q"], k=30))[:10]))

for n in (10, 6, 4):
    hits, spent = 0, 0.0
    for t, top in cache:
        s = time.time()
        res = ranked(reranker, t["q"], top[:n])[:3]
        spent += time.time() - s
        hits += is_hit(res, t)
    print(f"big reranker on {n:>2} chunks: {hits}/{len(tests)} | {spent / len(tests):.1f} sec per question")

client.close()