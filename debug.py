from rag_answer import hybrid_retrieve, rerank, client

q = "How many employees does the Infosys Group have?"
for c in rerank(q, hybrid_retrieve(q, k=10)):
    print(c["file"], "page", c["page"])
    print(c["text"])
    print("-----")
client.close()
