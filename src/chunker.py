from load import load_file
from pathlib import Path

def chunking_fixed_size(text, chunk_size, overlap):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")
    chunk_data = {}
    path = text["path"]
    text_data = text["text"]
    result = []
    step = chunk_size - overlap
    for i in range(0, len(text_data), step):
        text_chunk = text_data[i : i + chunk_size].strip()

        if text_chunk:
            result.append(text_chunk)

        if i + chunk_size >= len(text_data):
            break

    chunk_data["chunk"] = result
    chunk_data["path"] = path
    
    return chunk_data

if __name__ == "__main__":
    path = Path("data/beginner_source/basics/autogradqs_tutorial.py")

    text = load_file(path)
    result = chunking_fixed_size(text, chunk_size=500, overlap=100)
    print(result)