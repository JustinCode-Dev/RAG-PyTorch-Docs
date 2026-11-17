from pathlib import Path

path = Path("data/beginner_source/basics/autogradqs_tutorial.py")
def load_file(path):
    main_path = Path("data/beginner_source")
    rel_path = path.relative_to(main_path)
    data = {}
    text = path.read_text(encoding="utf-8")
    data["text"] = text
    data["path"] = rel_path.as_posix()
    return data