import glob
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from src.doc_load import load_pdf
from src.chunker import make_chunks

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = QdrantClient(path="qdrant_storage")


all_chunks = []
for path in sorted(glob.glob("data/*.pdf")):
    pages = load_pdf(path)
    chunks = make_chunks(pages)
    print(f"{path}: {len(pages)} pages, {len(chunks)} chunks")
    all_chunks.extend(chunks)

print("Total chunks:", len(all_chunks))

vectors = model.encode(
    [c["text"] for c in all_chunks],
    normalize_embeddings=True,
    batch_size=32,
    show_progress_bar=True,
)

if client.collection_exists("documind"):
    client.delete_collection("documind")

client.create_collection(
    collection_name="documind",
    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
)

points = [
    models.PointStruct(id=i, vector=vectors[i].tolist(), payload=all_chunks[i])
    for i in range(len(all_chunks))
]
client.upsert(collection_name="documind", points=points)
print("Saved:", client.count("documind").count)
client.close()