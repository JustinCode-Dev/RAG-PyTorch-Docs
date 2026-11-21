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
    chunks = chunking_fixed_size(text, path, chunk_size=500, overlap=100)
    retrieval_result = {}
    for query in question:
        q_id = query["id"]
        embs = embedding(model, query["question"], chunks, k=10)
        retrieval_result[q_id] = embs

    output = ranking(question, retrieval_result)
    print(output)
    
    mrr = MRR(output.values())
    print(mrr)
    for i in range(1, 11):
        print("---"*30)
        print(f"recall_{i}k")
        recallk = recall_k(output.values(), k=i)
        print(recallk)
    #key = "q003"
    #debug = debug_output(output, retrieval_result, key, k=10)
    #print(debug)