import ast
import json
import re
import sys
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

from generate_walkthroughs import cell_source, find_notebooks, find_outdated  # noqa: E402


class NotebookIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebooks = {
            path: json.loads(path.read_text(encoding="utf-8")) for path in find_notebooks()
        }

    def iterate_cells(self, cell_type):
        """Yield (readable cell name, cell) for every cell of the given type."""
        for path, notebook in self.notebooks.items():
            for number, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == cell_type:
                    yield f"{path.name} cell {number}", cell

    def test_all_notebooks_are_nbformat_four(self):
        self.assertGreaterEqual(len(self.notebooks), 60, "Expected the cookbook notebooks")
        for path, notebook in self.notebooks.items():
            with self.subTest(notebook=path.name):
                self.assertEqual(notebook.get("nbformat"), 4)
                self.assertIsInstance(notebook.get("cells"), list)

    def test_all_code_cells_parse_as_python(self):
        for name, cell in self.iterate_cells("code"):
            with self.subTest(cell=name):
                ast.parse(cell_source(cell), filename=name)

    def test_notebooks_are_committed_without_outputs(self):
        for name, cell in self.iterate_cells("code"):
            with self.subTest(cell=name):
                self.assertEqual(cell.get("outputs"), [], "clear all outputs first")

    def test_inline_code_in_markdown_is_closed(self):
        # An odd number of backticks means that text was cut off or a ` is missing.
        for name, cell in self.iterate_cells("markdown"):
            without_blocks = re.sub(r"```.*?```", "", cell_source(cell), flags=re.DOTALL)
            with self.subTest(cell=name):
                self.assertEqual(without_blocks.count("`") % 2, 0, "unbalanced backticks")

    def test_colab_links_point_to_this_notebook(self):
        for path, notebook in self.notebooks.items():
            with self.subTest(notebook=path.name):
                relative = path.relative_to(REPOSITORY_ROOT).as_posix()
                self.assertIn(f"/blob/master/{relative})", cell_source(notebook["cells"][0]))

    def test_walkthroughs_match_their_notebooks(self):
        outdated = [path.name for path in find_outdated()]
        self.assertEqual(outdated, [], "run: python scripts/generate_walkthroughs.py")


if __name__ == "__main__":
    unittest.main()
