from src.chunker import chunking_fixed_size
from sentence_transformers import SentenceTransformer
from src.load import load_file
from pathlib import Path
import torch
import json
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent

def encode_and_save(model, chunks, emb_path="chunk_embeddings.npy", chunks_path="chunks.json"):
    target_folder = ROOT_DIR / "cache"
    target_folder.mkdir(parents=True, exist_ok=True)

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts)
    np.save(target_folder/emb_path, embeddings)
    with open(target_folder/chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    return embeddings

def load_index(emb_path="chunk_embeddings.npy", chunks_path="chunks.json"):
    CACHE_DIR = ROOT_DIR / "cache"
    embeddings = np.load(CACHE_DIR / emb_path)
    with open(CACHE_DIR / chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return chunks, embeddings

def embedding(model, question, chunks, embed_file, k=3):
    query_embedding = model.encode(question)

    similarity_score = model.similarity(query_embedding, embed_file)
    k = min(k, len(chunks))
    top_scores, top_indices = torch.topk(similarity_score[0], k=k)

    result = []
    for rank, (score, idx) in enumerate(zip(top_scores, top_indices), start=1):
        text = chunks[idx.item()]["text"]
        data = {
            "rank" : rank,
            "score" : score.item(),
            "chunk_id": chunks[idx.item()]["chunk_id"],
            "text" : text,
            "path" : chunks[idx.item()]["path"]
        }
        result.append(data)
    
    return result