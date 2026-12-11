"""Выполнить ноутбук текущим Python и сохранить выводы каждой ячейки."""
import json
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    project = Path(__file__).resolve().parent
    notebook_path = project / "day5_practice.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    notebook.metadata.pop("widgets", None)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    with tempfile.TemporaryDirectory(prefix="day5-kernel-") as temporary:
        spec_dir = Path(temporary) / "kernels" / "day5-local"
        spec_dir.mkdir(parents=True)
        (spec_dir / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Day 5 local Python", "language": "python",
        }), encoding="utf-8")
        old_path = os.environ.get("JUPYTER_PATH", "")
        os.environ["JUPYTER_PATH"] = temporary + (os.pathsep + old_path if old_path else "")

        def save_progress(cell, cell_index, execute_reply):
            nbformat.write(notebook, notebook_path)
            print(f"Completed cell {cell_index + 1}/{len(notebook.cells)}", flush=True)

        client = NotebookClient(
            notebook, timeout=3600, kernel_name="day5-local",
            resources={"metadata": {"path": str(project)}},
            on_cell_executed=save_progress,
        )
        try:
            client.execute()
        finally:
            notebook.metadata.kernelspec = {
                "name": "python3", "display_name": "Python 3", "language": "python",
            }
            nbformat.write(notebook, notebook_path)
            if old_path:
                os.environ["JUPYTER_PATH"] = old_path
            else:
                os.environ.pop("JUPYTER_PATH", None)
    print("Notebook finished", flush=True)


if __name__ == "__main__":
    main()
