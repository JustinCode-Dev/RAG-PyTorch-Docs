from pathlib import Path
import re

def load_file(root_dir, allowed_ext=(".py", ".md", ".rst", ".txt")):
    main_path = Path(root_dir)
    document = []
    failed = []
    
    for file_path in main_path.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in allowed_ext:
            try:
                text = file_path.read_text(encoding="utf-8")

                if not text.strip():
                    continue

                document.append({
                    "text":re.sub(r"`([^<`]+?)\s*<[^>]*>`_{1,2}", r"\1", text),
                    "path": Path(*file_path.parts[2:]).as_posix()
                })

            except Exception as e:
                print(f"Failed to read {file_path}: {e}")
                failed.append((file_path.name, str(e)))

    print(f"Done! Success: {len(document)}, Failed: {len(failed)}")
    return document

if __name__ == "__main__":
    root_dir = "data/beginner_source"
    text = load_file(root_dir, allowed_ext=(".py", ".md", ".rst", ".txt"))
    print(text)