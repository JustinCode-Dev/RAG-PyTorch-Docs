from src.load import load_file
from pathlib import Path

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

def _recursive_split(text ,separators, chunk_size, overlap):
    if separators is None:
        separators = ["\n\n", "\n", " ", ""]

    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    selected_sep = ""
    remaining_seps = []
    for i in range(len(separators)):
        if separators[i] in text:
            selected_sep = separators[i]
            remaining_seps = separators[i+1:]
            break

    if selected_sep != "":
        splits = text.split(selected_sep)
    else:
        splits = list(text)

    current_chunk = []
    chunks = []
    current_len = 0

    for piece in splits:
        if len(piece) > chunk_size:
            if current_chunk:
                chunks.append(selected_sep.join(current_chunk))
                current_chunk = []
                current_len = 0
            chunks.extend(_recursive_split(piece, remaining_seps, chunk_size, overlap))
        else:
            if len(current_chunk) == 0:
                added_len = len(piece)
            else:
                added_len = len(piece) + len(selected_sep)

            if current_len + added_len > chunk_size and current_chunk:
                chunks.append(selected_sep.join(current_chunk))

                while current_chunk and (current_len > overlap or current_len + len(piece) + len(selected_sep) > chunk_size):
                    removed = current_chunk.pop(0)
                    current_len -= len(removed)
                    if current_chunk:
                        current_len -= len(selected_sep)

            current_chunk.append(piece)
            current_len += len(piece)
            if len(current_chunk) > 1:
                current_len += len(selected_sep)
    if current_chunk:
        chunks.append(selected_sep.join(current_chunk))
    return chunks

def recursive_chunks(text, source, chunk_size=500, overlap=100, separators=None):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")
    if overlap < 0:
        raise ValueError("overlap must be 0 or greater")

    raw_chunks = _recursive_split(text, separators, chunk_size, overlap)

    result = []
    for text_chunk in raw_chunks:
        clean_chunk = text_chunk.strip()
        if clean_chunk:
            result.append({
                "text" : clean_chunk,
                "path" : source,
                "chunk_id" : f"{source}::{len(result)}"
            })
            
    return result

if __name__ == "__main__":
    path = Path("data/beginner_source/basics/autogradqs_tutorial.py")
    separators = ["\n\n", "\n", " ", ""]
    load = load_file(path)
    text = load["text"]
    source = load["path"]

    dummy_text = "aaa bbb ccc ddd"
    recursive = _recursive_split(dummy_text, separators, chunk_size=7, overlap=3)
    #result = chunking_fixed_size(text, source, chunk_size=500, overlap=100)
    #print(result)
    print(recursive)