from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import sys

COLLECTION = "documind"
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = QdrantClient(path="qdrant_data")

def search(query, k=5):
    q_vec = model.encode(query, normalize_embeddings=True)
    res = client.query_points(
        collection_name=COLLECTION,
        query=q_vec.tolist(),
        limit=k,
    )
    return res.points

if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "How much earned leave can a government servant get?"
    for hit in search(query):
        p = hit.payload
        print(round(hit.score, 3), p["file"], p["page"])
        print(p["text"][:150].replace("\n", " "))
        print()
    client.close()
    