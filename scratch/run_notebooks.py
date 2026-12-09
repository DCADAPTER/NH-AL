import sys
import nbformat
from nbclient import NotebookClient


def execute_nb(path, timeout=1800):
    print(f"=== Executing {path} ===")
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3")
    client.execute()
    nbformat.write(nb, path)
    print(f"=== Completed {path} ===")
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            if out.output_type == "stream":
                print(f"[Cell {i} stdout]: {out.text.strip()}")
            elif out.output_type == "error":
                print(f"[Cell {i} ERROR]: {out.ename}: {out.evalue}")


if __name__ == "__main__":
    for target in sys.argv[1:]:
        execute_nb(target)
