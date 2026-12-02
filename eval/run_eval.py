from src.chunker import chunking_fixed_size, recursive_chunks
from src.load import load_file
from src.embed import embedding
from src.bm25 import bm25
from src.hybrid import rrf 
from src.rerank import rerank
from eval.metrics import MRR, recall_k
from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder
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

def run_hybrid(model, question, chunks, retrieval_k, k):
    retrieval_hybrid = {}
    for query in question:
        q_id = query["id"]
        dense_retrieve = embedding(model, query["question"], chunks, k=k)
        bm25_retrieve = bm25(query["question"], chunks, k=k)
        hybrid_retrieve = rrf(dense_retrieve, bm25_retrieve, k=retrieval_k)
        retrieval_hybrid[q_id] = hybrid_retrieve
    return retrieval_hybrid

def run_rerank(model, question, candidates, k):
    retrieval_rerank = {}
    for query in question:
        q_id = query["id"]
        candidate = candidates[q_id]
        rerank_retrieval = rerank(model, query["question"], candidate, k=k)
        retrieval_rerank[q_id] = rerank_retrieval
    return retrieval_rerank

# ============================== Debug Function ==============================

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

def debug_chunk(chunks, snippet):
    result = []
    for chunk in chunks:
        candidate = []
        if snippet in chunk["text"]:
            candidate.append({
                "chunk_id": chunk["chunk_id"],
                "length": len(chunk["text"]),
                "text": repr(chunk["text"])
            })
            result.append(candidate)
    return result

if __name__ == "__main__":
    main_path = "data/beginner_source/basics/autogradqs_tutorial.py"

    model_name_dense = "all-MiniLM-L6-v2"
    model_name_rerank = "cross-encoder/ms-marco-MiniLM-L6-v2"
    model_dense = SentenceTransformer(model_name_dense, local_files_only=True)
    model_rerank = CrossEncoder(model_name_rerank, local_files_only=True)

    with open("eval/question.json", "r", encoding="utf-8") as f:
        question = json.load(f)

    source = Path(main_path)
    load = load_file(source)
    text = load["text"]
    path = load["path"]

    chunk_size = 500
    overlap = 100
    chunks_fixed = chunking_fixed_size(text, path, chunk_size, overlap)
    chunks_recursive = recursive_chunks(text, path, chunk_size, overlap)

    # ============================= config =============================

    commit_hash = "5277794075fd393cf24f139ac978f96bc06b5aa3"
    corpus_root = "data/beginner_source"
    corpus_files = sorted({c["path"] for c in recursive_chunks})
    retrieval_k = 10
    candidate_k_cf = len(chunks_fixed)
    candidate_n_cf = len(chunks_fixed)

    candidate_k_cr = len(chunks_recursive)
    candidate_n_cr = len(chunks_recursive)

    retrieval_dense = {}
    retrieval_bm25 = {}
    
    for query in question:
        q_id = query["id"]
        dense_retrieve = embedding(model_dense, query["question"], chunks_recursive, k=retrieval_k)
        bm25_retrieve = bm25(query["question"], chunks_recursive, k=retrieval_k)

        retrieval_dense[q_id] = dense_retrieve
        retrieval_bm25[q_id] = bm25_retrieve

    # ==================================== Eval run ====================================

    retrieval_hybrid = run_hybrid(model_dense, question, chunks_recursive, retrieval_k, candidate_k_cr)

    rerank_candidates = run_hybrid(model_dense, question, chunks_recursive, candidate_n_cr, candidate_k_cr)
    retrieval_rerank = run_rerank(model_rerank, question, rerank_candidates, retrieval_k)

    output_dense = ranking(question, retrieval_dense)
    output_bm25 = ranking(question, retrieval_bm25)
    output_hybrid = ranking(question, retrieval_hybrid)
    output_rerank = ranking(question, retrieval_rerank)

    mrr_dense = MRR(output_dense.values())
    mrr_bm25 = MRR(output_bm25.values())
    mrr_hybrid = MRR(output_hybrid.values())
    mrr_rerank = MRR(output_rerank.values())

    ks = [1, 3, 5, 10]

    # ================================ Debug ================================

    debug_retrieve = debug_output(output_dense, retrieval_dense, key="q008", k=10)
    debug_chunks =  debug_chunk(chunks_recursive, question[7]["answer_snippet"])
    print(debug_retrieve)
    print(debug_chunks)

    # ============================ convert to json ============================

    dense_eval_result = {
        "n_questions": len(output_dense),
        "method": "Dense",
        "model_embedding": model_name_dense,
        "chunking": "recursive",
        "chunk_size": chunk_size, 
        "overlap": overlap,
        "retrieval_k": retrieval_k,
        "chunk_count": len(chunks_recursive),
        "file_count": len({c["path"] for c in chunks_recursive}),
        "corpus_root": corpus_root,
        "corpus_files": corpus_files,
        "rank": output_dense,
        "MRR": round(mrr_dense, 4),
        "recall": {i: round(recall_k(output_dense.values(), k=i), 4) for i in ks},
        "commit_hash": commit_hash
    }
    
    bm25_eval_result = {
        "n_questions": len(output_bm25),
        "method": "bm25",
        "chunking": "recursive",
        "tokenizer": "regex_w+",
        "chunk_size": chunk_size, 
        "overlap": overlap,
        "retrieval_k": retrieval_k,
        "chunk_count": len(chunks_recursive),
        "file_count": len({c["path"] for c in chunks_recursive}),
        "corpus_root": corpus_root,
        "corpus_files": corpus_files,
        "rank": output_bm25,
        "MRR": round(mrr_bm25, 4),
        "recall": {i: round(recall_k(output_bm25.values(), k=i), 4) for i in ks},
        "commit_hash": commit_hash
    }

    hybrid_eval_result = {
        "n_questions": len(output_hybrid),
        "method": "hybrid_rrf",
        "chunking": "recursive",
        "tokenizer": "regex_w+",
        "model_embedding": model_name_dense,
        "chunk_size": chunk_size, 
        "overlap": overlap,
        "retrieval_k": retrieval_k,
        "rrf_c": 60,
        "candidate_k": candidate_k_cr,
        "chunk_count": len(chunks_recursive),
        "file_count": len({c["path"] for c in chunks_recursive}),
        "corpus_root": corpus_root,
        "corpus_files": corpus_files, 
        "rank": output_hybrid,
        "MRR": round(mrr_hybrid, 4),
        "recall": {i: round(recall_k(output_hybrid.values(), k=i), 4) for i in ks},
        "commit_hash": commit_hash
    }

    rerank_eval_result = {
        "n_questions": len(output_rerank),
        "method": "hybrid_rrf+rerank",
        "chunking": "recursive",
        "tokenizer": "regex_w+",
        "model_embedding": model_name_dense,
        "reranker_model": model_name_rerank,
        "candidate_n": candidate_n_cr,
        "chunk_size": chunk_size, 
        "overlap": overlap,
        "retrieval_k": retrieval_k,
        "rrf_c": 60,
        "candidate_k": candidate_k_cr,
        "chunk_count": len(chunks_recursive),
        "file_count": len({c["path"] for c in chunks_recursive}),
        "corpus_root": corpus_root,
        "corpus_files": corpus_files,
        "rank": output_rerank,
        "MRR": round(mrr_rerank, 4),
        "recall": {i: round(recall_k(output_rerank.values(), k=i), 4) for i in ks},
        "commit_hash": commit_hash
    }

    path_dense = "result/dense_recursive_1file.json"
    path_bm25 = "result/bm25_recursive_2file.json"
    path_hybrid = "result/hybrid_recursive_2file.json"
    path_rerank = f"result/hybrid_rerank_n{candidate_n_cr}_recursive_2file.json"

    with open(path_dense, "w", encoding="utf-8") as d_file:
        json.dump(dense_eval_result, d_file, indent=2)

    with open(path_bm25, "w", encoding="utf-8") as b_file:
        json.dump(bm25_eval_result, b_file, indent=2)

    with open(path_hybrid, "w", encoding="utf-8") as h_file:
        json.dump(hybrid_eval_result, h_file, indent=2)

    with open(path_rerank, "w", encoding="utf-8") as r_file:
        json.dump(rerank_eval_result, r_file, indent=2)