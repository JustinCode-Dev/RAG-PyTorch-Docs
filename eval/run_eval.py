from src.chunker import chunking_fixed_size, recursive_split
from src.load import load_file
from src.embed import embedding, encode_and_save, load_index
from src.bm25 import bm25
from src.hybrid import rrf 
from src.rerank import rerank
from eval.metrics import MRR, recall_k
from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder
import json
import os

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

def run_retrieval(model, question, chunks, embed_file, k):
    retrieval_hybrid = {}
    retrieval_dense = {}
    retrieval_bm25 = {}
    for query in question:
        q_id = query["id"]
        dense_retrieve = embedding(model, query["question"], chunks, embed_file, k=k)
        bm25_retrieve = bm25(query["question"], chunks, k=k)
        hybrid_retrieve = rrf(dense_retrieve, bm25_retrieve, k=k)
        retrieval_dense[q_id] = dense_retrieve
        retrieval_bm25[q_id] = bm25_retrieve
        retrieval_hybrid[q_id] = hybrid_retrieve
    return retrieval_dense, retrieval_bm25, retrieval_hybrid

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
    model_name_rerank2 = "BAAI/bge-reranker-base"
    model_dense = SentenceTransformer(model_name_dense, local_files_only=True)
    model_rerank = CrossEncoder(model_name_rerank, local_files_only=True)
    model_rerank2 = CrossEncoder(model_name_rerank2, local_files_only=True)

    with open("eval/question.json", "r", encoding="utf-8") as f:
        questions = json.load(f)

    with open("eval/question_full_corpus.json", "r", encoding="utf-8") as p:
        questions_full = json.load(p)
        
    # ============================= config =============================

    chunk_size = 700
    overlap = 120
    commit_hash = "5277794075fd393cf24f139ac978f96bc06b5aa3"
    corpus_root = "data/beginner_source"
    q_path = "eval/question.json"
    q_corpus_path = "eval/question_full_corpus.json"
    emb_file = "cache/chunk_embeddings.npy"
    chunks_file = "cache/chunks.json"
    retrieval_k = 30
    rerank_k = 10
    ks = [1, 3, 5, 10]

    # ==================================== Eval run ====================================

    if os.path.exists(emb_file) and os.path.exists(chunks_file):
        recursive_chunks, chunk_embeddings = load_index(emb_file, chunks_file)
    else:
        root = Path(corpus_root)
        load = load_file(root)
        chunks_recursive = []
        for doc in load:
            text = doc["text"]
            source = doc["path"]
            chunks_recursive.extend(recursive_split(text, source, chunk_size, overlap))

        encode_and_save(model_dense, chunks_recursive, emb_file, chunks_file)
        recursive_chunks, chunk_embeddings = load_index(emb_file, chunks_file)

    corpus_files = sorted({c["path"] for c in recursive_chunks})

    print("Retrieving...")

    retrieval_dense, retrieval_bm25, retrieval_hybrid = run_retrieval(model_dense, questions_full, recursive_chunks, chunk_embeddings, retrieval_k)
    retrieval_rerank = run_rerank(model_rerank2, questions_full, retrieval_hybrid, retrieval_k)

    print("Calculating...")

    output_dense = ranking(questions_full, retrieval_dense)
    output_bm25 = ranking(questions_full, retrieval_bm25)
    output_hybrid = ranking(questions_full, retrieval_hybrid)
    output_rerank = ranking(questions_full, retrieval_rerank)

    mrr_dense = MRR(output_dense.values())
    mrr_bm25 = MRR(output_bm25.values())
    mrr_hybrid = MRR(output_hybrid.values())
    mrr_rerank = MRR(output_rerank.values())

    # ================================ Debug ================================

    debug_retrieve = debug_output(output_dense, retrieval_dense, key="q008", k=10)
    debug_retrieve_bm = debug_output(output_bm25, retrieval_dense, key="q008", k=10)
    #debug_chunks =  debug_chunk(recursive_chunks, question[7]["answer_snippet"])[:4]
    print(debug_retrieve_bm)
    print(debug_retrieve)
    #print(debug_chunks)

# ===========================================================================================
# ===================================== convert to json =====================================
# ===========================================================================================
    print("Converting to JSON...")

    dense_eval_result = {
        "n_questions": len(output_dense),
        "question_path": q_corpus_path,
        "method": "Dense",
        "model_embedding": model_name_dense,
        "chunking": "recursive",
        "chunk_size": chunk_size, 
        "overlap": overlap,
        "retrieval_k": retrieval_k,
        "chunk_count": len(recursive_chunks),
        "file_count": len({c["path"] for c in recursive_chunks}),
        "corpus_root": corpus_root,
        "corpus_files": corpus_files,
        "rank": output_dense,
        "MRR": round(mrr_dense, 4),
        "recall": {i: round(recall_k(output_dense.values(), k=i), 4) for i in ks},
        "commit_hash": commit_hash
    }
    
    bm25_eval_result = {
        "n_questions": len(output_bm25),
        "question_path": q_corpus_path,
        "method": "bm25",
        "chunking": "recursive",
        "tokenizer": "regex_w+",
        "chunk_size": chunk_size, 
        "overlap": overlap,
        "retrieval_k": retrieval_k,
        "chunk_count": len(recursive_chunks),
        "file_count": len({c["path"] for c in recursive_chunks}),
        "corpus_root": corpus_root,
        "corpus_files": corpus_files,
        "rank": output_bm25,
        "MRR": round(mrr_bm25, 4),
        "recall": {i: round(recall_k(output_bm25.values(), k=i), 4) for i in ks},
        "commit_hash": commit_hash
    }

    hybrid_eval_result = {
        "n_questions": len(output_hybrid),
        "question_path": q_corpus_path,
        "method": "hybrid_rrf",
        "chunking": "recursive",
        "tokenizer": "regex_w+",
        "model_embedding": model_name_dense,
        "chunk_size": chunk_size, 
        "overlap": overlap,
        "retrieval_k": retrieval_k,
        "rrf_c": 60,
        "chunk_count": len(recursive_chunks),
        "file_count": len({c["path"] for c in recursive_chunks}),
        "corpus_root": corpus_root,
        "corpus_files": corpus_files, 
        "rank": output_hybrid,
        "MRR": round(mrr_hybrid, 4),
        "recall": {i: round(recall_k(output_hybrid.values(), k=i), 4) for i in ks},
        "commit_hash": commit_hash
    }

    rerank_eval_result = {
        "n_questions": len(output_rerank),
        "question_path": q_corpus_path,
        "method": "hybrid_rrf+rerank",
        "chunking": "recursive",
        "tokenizer": "regex_w+",
        "model_embedding": model_name_dense,
        "reranker_model": model_name_rerank2,
        "chunk_size": chunk_size, 
        "overlap": overlap,
        "retrieval_k": retrieval_k,
        "rrf_c": 60,
        "chunk_count": len(recursive_chunks),
        "file_count": len({c["path"] for c in recursive_chunks}),
        "corpus_root": corpus_root,
        "corpus_files": corpus_files,
        "rank": output_rerank,
        "MRR": round(mrr_rerank, 4),
        "recall": {i: round(recall_k(output_rerank.values(), k=i), 4) for i in ks},
        "commit_hash": commit_hash
    }

    path_dense = "result/full_corpus/dense_recursive_full_corpus.json"
    path_bm25 = "result/full_corpus/bm25_recursive_full_corpus.json"
    path_hybrid = "result/full_corpus/hybrid_recursive_full_corpus.json"
    path_rerank = f"result/full_corpus/hybrid_rerank_n{retrieval_k}_recursive_full_corpus.json"

    with open(path_dense, "w", encoding="utf-8") as d_file:
        json.dump(dense_eval_result, d_file, indent=2)

    with open(path_bm25, "w", encoding="utf-8") as b_file:
        json.dump(bm25_eval_result, b_file, indent=2)

    with open(path_hybrid, "w", encoding="utf-8") as h_file:
        json.dump(hybrid_eval_result, h_file, indent=2)

    with open(path_rerank, "w", encoding="utf-8") as r_file:
        json.dump(rerank_eval_result, r_file, indent=2)