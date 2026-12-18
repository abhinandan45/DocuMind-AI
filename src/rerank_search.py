from sentence_transformers import CrossEncoder

from hybrid_search import search as hybrid_search

reranker = CrossEncoder("BAAI/bge-reranker-base")


def search(query, k=5, candidates=30):
    cands = hybrid_search(query, k=candidates)
    pairs = [(query, c.payload["text"]) for c in cands]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(cands, scores), key=lambda x: x[1], reverse=True)[:k]
    for c, s in ranked:
        c.score = float(s)
    return [c for c, _ in ranked]

