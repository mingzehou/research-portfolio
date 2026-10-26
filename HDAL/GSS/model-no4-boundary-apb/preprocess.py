from pathlib import Path


if __name__ == "__main__":
    src = Path("../v1/preprocess.py").resolve()
    if not src.exists():
        raise SystemExit("Shared preprocess script not found at ../v1/preprocess.py")
    namespace = {"__name__": "__main__", "__file__": str(src)}
    code = compile(src.read_text(encoding="utf-8"), str(src), "exec")
    exec(code, namespace)
