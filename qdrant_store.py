from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from doc_load import load_pdf
from chunker import make_chunks

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = QdrantClient(path="qdrant_storage")

pages = load_pdf("data/ccs_leave_rules.pdf")
chunks = make_chunks(pages)
vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)

if not client.collection_exists("documind"):
    client.create_collection(
        collection_name="documind",
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
    )

points = [
    models.PointStruct(id=i, vector=vectors[i].tolist(), payload=chunks[i])
    for i in range(len(chunks))
]
client.upsert(collection_name="documind", points=points)
print("Saved:", client.count("documind").count)
client.close()