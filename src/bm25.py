from rank_bm25 import BM25Okapi
from src.load import load_file
from pathlib import Path
from src.chunker import chunking_fixed_size
import numpy as np
import json
import re

def bm25(question, chunks, k):
    tokenized_chunk = [re.findall(r"\w+", chunk["text"].lower()) for chunk in chunks]
    tokenized_query = re.findall(r"\w+", question.lower())
    bm25_chunk = BM25Okapi(tokenized_chunk)
    score = bm25_chunk.get_scores(tokenized_query)
    k = min(k, len(chunks))
    top_k = np.argsort(score)[::-1][:k]

    bm25_result = []
    for rank, i in enumerate(top_k, start=1):
        search_hit = {
            "rank": rank,
            "score": float(score[i]),
            "chunk_id": chunks[i]["chunk_id"],
            "text": chunks[i]["text"],
            "path": chunks[i]["path"]
        }
        bm25_result.append(search_hit)
    return bm25_result

if __name__ == "__main__":
    path = Path("data/beginner_source/basics/autogradqs_tutorial.py")
    with open("eval/question.json", "r", encoding="utf-8") as f:
        question = json.load(f)
    
        load = load_file(path)
        chunks = chunking_fixed_size(load["text"], load["path"], chunk_size=500, overlap=100)
        for i in range(len(question)):
            query = question[i]["question"]
            bm25_retrieval = bm25(query, chunks, k=10)
            print(bm25_retrieval)