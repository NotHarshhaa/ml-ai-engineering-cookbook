"""Run notebooks from top to bottom and report the ones that crash.

    python scripts/run_notebooks.py                        # every notebook (slow!)
    python scripts/run_notebooks.py 02-* 11-*/01*          # only some of them

Needs `pip install nbclient ipykernel`. Nothing is written to the repository:
notebooks run in a temporary folder and their outputs are thrown away.
"""
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def select_notebooks(patterns):
    """'02-*' selects a module, '02-*/01*' selects single notebooks."""
    if not patterns:
        patterns = ["[0-9][0-9]-*"]
    selected = set()
    for pattern in patterns:
        pattern = pattern.replace("\\", "/").rstrip("/").removesuffix(".ipynb")
        pattern = f"{pattern}.ipynb" if "/" in pattern else f"{pattern}/*.ipynb"
        selected.update(REPOSITORY_ROOT.glob(pattern))
    return sorted(selected)


def run(notebook_path):
    """Return None if the notebook works, otherwise the error message."""
    notebook = nbformat.read(notebook_path, as_version=4)
    # On Windows a file can stay locked for a moment after the kernel stops.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        client = NotebookClient(notebook, timeout=1800, kernel_name="python3",
                                resources={"metadata": {"path": folder}})
        try:
            client.execute()
        except CellExecutionError as error:
            return str(error)
    return None


def main():
    notebooks = select_notebooks(sys.argv[1:])
    if not notebooks:
        print("no notebook matches")
        return 1

    failures = 0
    for notebook_path in notebooks:
        start = time.perf_counter()
        error = run(notebook_path)
        status = "FAILED" if error else "ok"
        name = notebook_path.relative_to(REPOSITORY_ROOT).as_posix()
        print(f"{status:6s} {time.perf_counter() - start:6.1f}s  {name}", flush=True)
        if error:
            failures += 1
            print(error)
    print(f"{len(notebooks) - failures}/{len(notebooks)} notebooks ran without errors")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
