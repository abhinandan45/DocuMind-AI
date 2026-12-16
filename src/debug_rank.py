from hybrid_search import payloads, dense_ranked, bm25_ranked, client

query = "What is an officially valid document?"
cid = 842
n = len(payloads)

dense = dense_ranked(query, n)
bm = bm25_ranked(query, n)

print("Dense rank:", dense.index(cid) + 1)
print("BM25 rank:", bm.index(cid) + 1)
print(payloads[cid]["text"][:400])
client.close()