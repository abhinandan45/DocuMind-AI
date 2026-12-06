from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

texts = [
     "How many days of casual leave are allowed?",
    "Entitlement of casual leave in a year",
    "Procedure for income tax filing",
]

vectors = model.encode(texts,normalize_embeddings=True)
print(vectors.shape)


print("sawal vs casual leave:", vectors[0] @ vectors[1])
print("sawal vs income tax  :", vectors[0] @ vectors[2])