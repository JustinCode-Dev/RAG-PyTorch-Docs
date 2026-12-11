from src.load import load_file
from src.chunker import chunking_fixed_size, recursive_split
from src.bm25 import bm25
from src.embed import embedding, load_index
from sentence_transformers import SentenceTransformer
from pathlib import Path
import json

def rrf(dense_result, bm25_result, k= 10, c=60):
    rrf_score = {}
    chunk_map   = {}
    for result in [dense_result, bm25_result]:
        for item in result:
            c_id = item["chunk_id"]
            chunk_map [c_id] = {"text": item["text"], "path": item["path"]}

            rrf_score[c_id] = rrf_score.get(c_id, 0) + 1 / (c + item["rank"])

    sorted_rrf = sorted(rrf_score.items(), key=lambda x: x[1], reverse=True)[:k]

    final_result = [
        {
            "rank": rank,
            "score": score,
            "chunk_id": c_id,
            "text": chunk_map[c_id]["text"],
            "path": chunk_map[c_id]["path"]   
        }
        for rank, (c_id, score) in enumerate(sorted_rrf, start=1)
    ]

    return final_result