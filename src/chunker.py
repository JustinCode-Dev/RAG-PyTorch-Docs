from src.load import load_file
from pathlib import Path
import re

def chunking_fixed_size(text, source, chunk_size, overlap):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")
    if overlap < 0:
        raise ValueError("overlap must be 0 or greater")
    
    result = []
    
    step = chunk_size - overlap
    for i in range(0, len(text), step):
        
        text_chunk = text[i : i + chunk_size].strip()
        
        if text_chunk:
            result.append({
                "text" : text_chunk,
                "path" : source,
                "chunk_id" : f"{source}::{len(result)}"
            })

        if i + chunk_size >= len(text):
            break
    
    return result

def _split_keep_sep(text, separators):
    if separators == "":
        return list(text)
    parts = re.split(f"({re.escape(separators)})", text)

    result = []
    for i in range(0, len(parts), 2):
        if i + 1 < len(parts) and parts[i].strip():
            result.append(parts[i] + parts[i+1])
    if parts[-1].strip():
        result.append(parts[-1])
    return result

def _split_units(text, separators, chunk_size):
    if separators is None:
            separators = ["\n\n", "\n", " ", ""]
    
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    
    selected_sep = ""
    remaining_seps = []
        
    for i in range(len(separators)):
        if separators[i] in text:
            selected_sep = separators[i]
            remaining_seps = separators[i+1:]
            break

    units = []

    for piece in _split_keep_sep(text, selected_sep):
        if len(piece) > chunk_size:
            units.extend(_split_units(piece, remaining_seps, chunk_size))
        elif piece.strip():
            units.append(piece)

    return units
            
def _pack_chunks(text ,separators, chunk_size, overlap):
    if separators is None:
        separators = ["\n\n", "\n", " ", ""]

    units = _split_units(text, separators, chunk_size)
    
    current_chunk = []
    chunks = []
    current_len = 0

    for piece in units:
        if current_len + len(piece) > chunk_size and current_chunk:
            chunks.append("".join(current_chunk).strip())

            while current_chunk and (current_len > overlap or current_len + len(piece) > chunk_size):
                removed = current_chunk.pop(0)
                current_len -= len(removed)

        current_chunk.append(piece)
        current_len += len(piece)

    if current_chunk:
        chunks.append("".join(current_chunk).strip())

    return chunks

def recursive_split(text, source, chunk_size=500, overlap=100, separators=["\n\n", "\n", " ", ""]):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")
    if overlap < 0:
        raise ValueError("overlap must be 0 or greater")

    raw_chunks = _pack_chunks(text, separators, chunk_size, overlap)

    result = []
    for text_chunk in raw_chunks:
        clean_chunk = text_chunk.strip()
        if clean_chunk:
            result.append({
                "text" : clean_chunk,
                "path" : source,
                "chunk_id" : f"{source}::{len(result)}",
            })
            
    return result

if __name__ == "__main__":
    root_dir = "data/beginner_source"
    separators = ["\n\n", "\n", " ", ""]
    load = load_file(root_dir)
    docs = []
    for doc in load:
        text = doc["text"]
        source = doc["path"]
        docs.extend(recursive_split(text, source, chunk_size=500, overlap=100))

    print(docs)
    #recursive = _recursive_split(text ,separators, chunk_size=500, overlap=100)

    #result = chunking_fixed_size(text, source, chunk_size=500, overlap=100)
    #print(result) data/beginner_source/basics/autogradqs_tutorial.py