from sentence_transformers import SentenceTransformer
from doc_load import load_pdf
from chunker import make_chunks

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

pages = load_pdf("data/ccs_leave_rules.pdf")
chunks = make_chunks(pages)

texts = [c["text"] for c in chunks]
vectors = model.encode(texts, normalize_embeddings=True)
print(vectors.shape)

query = query = "Represent this sentence for searching relevant passages: Form 5"
q_vec = model.encode([query], normalize_embeddings=True)[0]

scores = vectors @ q_vec
top = scores.argsort()[::-1][:3]

for i in top:
    print(round(float(scores[i]), 3), chunks[i]["page"])
    print(chunks[i]["text"][:200])
    print("-----")


