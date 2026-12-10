from rag_answer import hybrid_retrieve, rerank, client

q = "How many employees did Infosys have on March 31, 2026?"
for c in rerank(q, hybrid_retrieve(q, k=10)):
    print(c["file"], "page", c["page"])
    print(c["text"][:200])
    print("-----")
client.close()