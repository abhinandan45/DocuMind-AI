import re
from types import SimpleNamespace

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

COLLECTION = "documind"
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = QdrantClient(path="qdrant_data")


def tokenize(text):
    return re.findall(r"\w+", text.lower())


# Qdrant se saare chunks nikaal ke BM25 ka index banao
points, _ = client.scroll(COLLECTION, limit=5000, with_payload=True)
payloads = {p.id: p.payload for p in points}
ids = list(payloads)
bm25 = BM25Okapi([tokenize(payloads[i]["text"]) for i in ids])


def dense_ranked(query, n):
    q_vec = model.encode(query, normalize_embeddings=True)
    res = client.query_points(COLLECTION, query=q_vec.tolist(), limit=n)
    return [p.id for p in res.points]


def bm25_ranked(query, n):
    scores = bm25.get_scores(tokenize(query))
    top = sorted(range(len(ids)), key=lambda j: scores[j], reverse=True)[:n]
    return [ids[j] for j in top]


def search(query, k=5, pool=20):
    fused = {}
    for ranking in (dense_ranked(query, pool), bm25_ranked(query, pool)):
        for rank, cid in enumerate(ranking, start=1):
            fused[cid] = fused.get(cid, 0) + 1 / (60 + rank)
    best = sorted(fused, key=fused.get, reverse=True)[:k]
    return [SimpleNamespace(id=c, score=fused[c], payload=payloads[c]) for c in best]


if __name__ == "__main__":
    import sys
    query = " ".join(sys.argv[1:]) or "Which documents are valid for customer identification?"
    for hit in search(query):
        p = hit.payload
        print(round(hit.score, 4), p["file"], p["page"])
        print(p["text"][:150].replace("\n", " "))
        print()
    client.close()