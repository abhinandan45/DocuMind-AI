from hybrid_search import payloads, search, client

query = "What is an officially valid document?"
retrieved = {h.id for h in search(query, k=5)}

lst = [(cid, p["page"]) for cid, p in payloads.items()
       if p["file"] == "rbi_kyc.pdf" and "driving licen" in p["text"].lower()]

print("Chunks with 'driving licence':", lst)
print("Of these, retrieved in top 5:", [c for c, _ in lst if c in retrieved])
client.close()