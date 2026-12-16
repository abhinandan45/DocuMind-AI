from sentence_transformers import SentenceTransformer
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

sentences = [
    "How much earned leave can an employee take?",
    "A government servant is entitled to earned leave every year.",
    "The weather is sunny today.",
]

vecs = model.encode(sentences, normalize_embeddings=True)

print(vecs.shape)
print(vecs[0] @ vecs[1])
print(vecs[0] @ vecs[2])