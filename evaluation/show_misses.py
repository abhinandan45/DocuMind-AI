import json
from src.rag_answer import hybrid_retrieve, rerank, client

tests = json.load(open("evaluation/test_set.json", encoding="utf-8"))
misses = [
    "How many employees did Infosys have on March 31, 2026?",
    "What does periodic updation of KYC mean?",
    "What was the total equity as at March 31, 2026?",
    "What were the net deferred tax assets as at March 31, 2026?",
]

for t in tests:
    if t["q"] in misses:
        print("\nQ:", t["q"], "| expected:", t["file"], t["pages"])
        for c in rerank(t["q"], hybrid_retrieve(t["q"], k=10)):
            print("  got:", c["file"], c["page"])
client.close()