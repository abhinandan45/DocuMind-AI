import time
from src.rag_answer import hybrid_retrieve, rerank, ask_llm, client

q = "What is the capital of France?"

t = time.time()
pool = hybrid_retrieve(q, k=30)
print("hybrid search :", round(time.time() - t, 1), "sec")

t = time.time()
top = rerank(q, pool)
print("rerank (30)   :", round(time.time() - t, 1), "sec")

t = time.time()
ask_llm("Reply with only the word YES")
print("1 LLM call    :", round(time.time() - t, 1), "sec")

client.close()