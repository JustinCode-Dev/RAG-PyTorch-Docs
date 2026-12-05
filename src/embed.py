from src.chunker import chunking_fixed_size
from sentence_transformers import SentenceTransformer
from src.load import load_file
from pathlib import Path
import torch
import json
import numpy as np

def encode_and_save(model, chunks, emb_path="cache/chunk_embeddings.npy", chunks_path="cache/chunks.json"):
    text = [c["text"] for c in chunks]
    embeddings = model.encode(text)
    np.save(emb_path, embeddings)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    return embeddings

def load_index(emb_path="cache/chunk_embeddings.npy", chunks_path="cache/chunks.json"):
    embeddings = np.load(emb_path)
    with open(chunks_path, "r", encoding="utf-8") as f:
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

if __name__ == "__main__":
    model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    path = Path("data/beginner_source/basics/autogradqs_tutorial.py")
    with open("eval/question.json", "r", encoding="utf-8") as f:
        question = json.load(f)

    load = load_file(path)
    chunks = chunking_fixed_size(load["text"], load["path"], chunk_size=500, overlap=100)

    for i in range(len(question)):
        quest = question[i]["question"]
        embed = embedding(model, quest, chunks, k=3)
        print(embed)