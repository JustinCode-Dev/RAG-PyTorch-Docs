from src.chunker import chunking_fixed_size
from sentence_transformers import SentenceTransformer
from src.load import load_file
from pathlib import Path
import torch
import json

def embedding(model, question, chunks, k=3):
    text = [c["text"] for c in chunks]
    chunk_embeddings = model.encode(text)

    query_embedding = model.encode(question)

    similarity_score = model.similarity(query_embedding, chunk_embeddings)
    k = min(k, len(chunks))
    top_scores, top_indices = torch.topk(similarity_score[0], k=k)

    result = []
    for rank, (score, idx) in enumerate(zip(top_scores, top_indices), start=1):
        text = chunks[idx.item()]["text"]
        data = {
            "rank" : rank,
            "score" : score.item(),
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