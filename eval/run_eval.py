from src.chunker import chunking_fixed_size
from src.load import load_file
from src.embed import embedding
from src.bm25 import bm25
from src.hybrid import rrf 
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

def run_hybrid(model, question, chunks, retrieval_k, k):
    retrieval_hybrid = {}
    for query in question:
        q_id = query["id"]
        dense_retrieve = embedding(model, query["question"], chunks, k=k)
        bm25_retrieve = bm25(query["question"], chunks, k=k)
        hybrid_retrieve = rrf(dense_retrieve, bm25_retrieve, k=retrieval_k)
        retrieval_hybrid[q_id] = hybrid_retrieve
    return retrieval_hybrid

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
    commit_hash = "5277794075fd393cf24f139ac978f96bc06b5aa3"
    retrieval_k = 10
    candidate_k = len(chunks)

    retrieval_dense = {}
    retrieval_bm25 = {}
    
    for query in question:
        q_id = query["id"]
        dense_retrieve = embedding(model, query["question"], chunks, k=retrieval_k)
        bm25_retrieve = bm25(query["question"], chunks, k=retrieval_k)

        retrieval_dense[q_id] = dense_retrieve
        retrieval_bm25[q_id] = bm25_retrieve

    retrieval_hybrid = run_hybrid(model, question, chunks, retrieval_k, candidate_k)

    output_dense = ranking(question, retrieval_dense)
    output_bm25 = ranking(question, retrieval_bm25)
    output_hybrid = ranking(question, retrieval_hybrid)

    mrr_dense = MRR(output_dense.values())
    mrr_bm25 = MRR(output_bm25.values())
    mrr_hybrid = MRR(output_hybrid.values())

    ks = [1, 3, 5, 10]

    dense_eval_result = {
        "n_questions": len(output_dense),
        "method": "Dense",
        "model_embedding": "all-MiniLM-L6-v2",
        "chunking": "fixed_size",
        "chunk_size": chunk_size, 
        "overlap": overlap,
        "retrieval_k": retrieval_k,
        "chunk_count": len(chunks),
        "file_count": len({c["path"] for c in chunks}),
        "rank": output_dense,
        "MRR": round(mrr_dense, 4),
        "recall": {i: round(recall_k(output_dense.values(), k=i), 4) for i in ks},
        "commit_hash": commit_hash
    }
    
    bm25_eval_result = {
        "n_questions": len(output_bm25),
        "method": "bm25",
        "chunking": "fixed_size",
        "tokenizer": "lower+whitespace",
        "chunk_size": chunk_size, 
        "overlap": overlap,
        "retrieval_k": retrieval_k,
        "chunk_count": len(chunks),
        "file_count": len({c["path"] for c in chunks}),
        "rank": output_bm25,
        "MRR": round(mrr_bm25, 4),
        "recall": {i: round(recall_k(output_bm25.values(), k=i), 4) for i in ks},
        "commit_hash": commit_hash
    }

    hybrid_eval_result = {
        "n_questions": len(output_hybrid),
        "method": "hybrid_rrf",
        "chunking": "fixed_size",
        "tokenizer": "lower+whitespace",
        "model_embedding": "all-MiniLM-L6-v2",
        "chunk_size": chunk_size, 
        "overlap": overlap,
        "retrieval_k": retrieval_k,
        "rrf_c": 60,
        "candidate_k": candidate_k,
        "chunk_count": len(chunks),
        "file_count": len({c["path"] for c in chunks}),
        "rank": output_hybrid,
        "MRR": round(mrr_hybrid, 4),
        "recall": {i: round(recall_k(output_hybrid.values(), k=i), 4) for i in ks},
        "commit_hash": commit_hash
    }

    path_dense = "result/dense_fixed_1file.json"
    path_bm25 = "result/bm25_fixed_1file.json"
    path_hybrid = "result/hybrid_fixed_1file.json"

    with open(path_dense, "w", encoding="utf-8") as d_file:
        json.dump(dense_eval_result, d_file, indent=2)

    with open(path_bm25, "w", encoding="utf-8") as b_file:
        json.dump(bm25_eval_result, b_file, indent=2)

    with open(path_hybrid, "w", encoding="utf-8") as h_file:
        json.dump(hybrid_eval_result, h_file, indent=2)