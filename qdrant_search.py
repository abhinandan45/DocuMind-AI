from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = QdrantClient(path="qdrant_storage")

prefix = "Represent this sentence for searching relevant passages: "
q = model.encode([prefix + "What happens to leave if a government servant is dismissed?"],
                 normalize_embeddings=True)[0]

res = client.query_points("documind", query=q.tolist(), limit=3).points
for r in res:
    print(round(r.score, 3), r.payload["page"])
    print(r.payload["text"][:150])
    print("-----")

client.close()
