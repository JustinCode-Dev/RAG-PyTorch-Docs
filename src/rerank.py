import numpy as np

def rerank(model, question, candidates, k):
    pairs = [[question, item["text"]] for item in candidates]
    scores = model.predict(pairs)
    top_k = np.argsort(scores)[::-1][:k]

    rerank_result = []
    for rank, i in enumerate(top_k, start=1):
        search_hit = {
            "rank": rank,
            "score": float(scores[i]),
            "chunk_id": candidates[i]["chunk_id"],
            "text": candidates[i]["text"],
            "path": candidates[i]["path"]
        }
        rerank_result.append(search_hit)
    return rerank_result