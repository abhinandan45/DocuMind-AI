# import glob
# from qdrant_client import QdrantClient, models
# from sentence_transformers import SentenceTransformer
# from src.doc_load import load_pdf
# from src.chunker import make_chunks

# model = SentenceTransformer("BAAI/bge-small-en-v1.5")
# client = QdrantClient(path="qdrant_storage")

# all_chunks = []
# for path in sorted(glob.glob("data/*.pdf")):
#     pages = load_pdf(path)
#     chunks = make_chunks(pages)
#     print(f"{path}: {len(pages)} pages, {len(chunks)} chunks")
#     all_chunks.extend(chunks)

# print("Total chunks:", len(all_chunks))

# vectors = model.encode(
#     [c["text"] for c in all_chunks],
#     normalize_embeddings=True,
#     batch_size=32,
#     show_progress_bar=True,
# )

# if client.collection_exists("documind"):
#     client.delete_collection("documind")

# client.create_collection(
#     collection_name="documind",
#     vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
# )

# points = [
#     models.PointStruct(id=i, vector=vectors[i].tolist(), payload=all_chunks[i])
#     for i in range(len(all_chunks))
# ]
# client.upsert(collection_name="documind", points=points)
# print("Saved:", client.count("documind").count)
# client.close()






from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

from doc_load import load_all_pdfs
from chunker import chunk_pages

COLLECTION = "documind"

pages = load_all_pdfs("data")
chunks = chunk_pages(pages)

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
vectors = model.encode(
    [c["text"] for c in chunks],
    normalize_embeddings=True,
    show_progress_bar=True,
)

client = QdrantClient(path="qdrant_data")
if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)
client.create_collection(
    collection_name=COLLECTION,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

points = [
    PointStruct(id=i, vector=vectors[i].tolist(), payload=chunks[i])
    for i in range(len(chunks))
]
client.upsert(collection_name=COLLECTION, points=points)
print(client.count(COLLECTION))