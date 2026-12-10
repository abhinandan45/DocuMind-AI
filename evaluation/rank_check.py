import json
from src.rag_answer import hybrid_retrieve, client

tests = json.load(open("evaluation/test_set.json", encoding="utf-8"))
misses = [
    "How many employees did Infosys have on March 31, 2026?",
    "What was the total equity as at March 31, 2026?",
    "What were the net deferred tax assets as at March 31, 2026?",
]

for t in tests:
    if t["q"] not in misses:
        continue
    pool = hybrid_retrieve(t["q"], k=30)
    ranks = [i + 1 for i, c in enumerate(pool)
             if c["file"] == t["file"] and c["page"] in t["pages"]]
    print(t["q"][:55], "->", ranks if ranks else "NOT IN TOP 30")

client.close()