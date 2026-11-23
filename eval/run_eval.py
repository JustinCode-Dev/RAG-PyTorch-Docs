from src.chunker import chunking_fixed_size
from src.load import load_file
from src.embed import embedding
from eval.metrics import MRR, recall_k
from pathlib import Path
from sentence_transformers import SentenceTransformer
import json

def ranking(question, retrieval_result):
    rank_result = {}

    for query in question:
        answer_snippet = query["answer_snippet"]
        if not answer_snippet:
            continue
        q_id = query["id"]
        rank_result[q_id] = None
        retrieval = retrieval_result[q_id]
        
        for item in retrieval:
            if answer_snippet in item["text"] and item["path"] == query["source"]:
                rank_result[q_id] = item["rank"]
                break
            
    return rank_result

def debug_output(output, retrieval_result, key, k):
    debug_result = {}
    chunk_candidates = []
    rank = output[key]
    debug_result["rank"] = rank
    for i in range(k):
        chunk = {}
        text = retrieval_result[key][i]["text"]
        chunk[f"rank_{i+1}"] = text
        chunk_candidates.append(chunk)
    debug_result["text"] = chunk_candidates
    return debug_result

if __name__ == "__main__":
    main_path = "data/beginner_source/basics/autogradqs_tutorial.py"
    model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    with open("eval/question.json", "r", encoding="utf-8") as f:
        question = json.load(f)

    source = Path(main_path)
    load = load_file(source)
    text = load["text"]
    path = load["path"]

    chunk_size = 500
    overlap = 100
    chunks = chunking_fixed_size(text, path, chunk_size, overlap)

    retrieval_result = {}
    for query in question:
        q_id = query["id"]
        embs = embedding(model, query["question"], chunks, k=10)
        retrieval_result[q_id] = embs

    output = ranking(question, retrieval_result)
    print(output)
    mrr = MRR(output.values())
    print(mrr)

    eval_result = {
        "n_questions": 9,
        "method": "Dense",
        "model_embedding": "all-MiniLM-L6-v2",
        "chunking": "fixed_size",
        "chunk_size": chunk_size, 
        "overlap": overlap,
        "retrieval_k": 10,
        "chunk_count": len(chunks),
        "file_count": len({c["path"] for c in chunks}),
        "rank": output,
        "MRR": round(mrr, 4),
        "recall": {i: round(recall_k(output.values(), k=i), 4) for i in range(1, 11)},
        "hash_commit": "5277794075fd393cf24f139ac978f96bc06b5aa3"
    }

    path = "result/dense_fixed_1file.json"
    with open(path, "w", encoding="utf-8") as file:
        json.dump(eval_result, file, indent=2)
    
    #for i in range(1, 11):
    #    print("---"*30)
    #    print(f"recall_{i}k")
    #    recallk = recall_k(output.values(), k=i)
    #    print(recallk)
    #key = "q003"
    #debug = debug_output(output, retrieval_result, key, k=10)
    #print(debug)