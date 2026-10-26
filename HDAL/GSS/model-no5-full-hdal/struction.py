import os

def generate_tree_and_py_content(root_dir=".", output_file="struction.txt"):
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("=== 目录结构 ===\n")
        for dirpath, dirnames, filenames in os.walk(root_dir):
            level = dirpath.replace(root_dir, "").count(os.sep)
            indent = "│   " * (level)
            f.write(f"{indent}├── {os.path.basename(dirpath)}/\n")
            subindent = "│   " * (level + 1)
            for filename in filenames:
                f.write(f"{subindent}├── {filename}\n")

        f.write("\n\n=== .py 文件内容 ===\n\n")

        for dirpath, _, filenames in os.walk(root_dir):
            for filename in filenames:
                if filename.endswith(".py"):
                    filepath = os.path.join(dirpath, filename)
                    f.write(f"--- {filepath} ---\n")
                    try:
                        with open(filepath, "r", encoding="utf-8") as pyfile:
                            content = pyfile.read()
                            f.write(content)
                    except Exception as e:
                        f.write(f"无法读取文件: {e}\n")
                    f.write("\n\n")

if __name__ == "__main__":
    generate_tree_and_py_content()
    print("目录结构和 .py 文件内容已输出到 struction.txt")
