"""Runs the Python examples in the README and the docs (#102).

Each page is one test. Its ```python blocks run in order and share variables,
as later blocks build on earlier ones. If a line says what it prints, like

    print(plan.cat_ebits_per_step)  # 4: Bell pairs per step

then that number is checked too. Blocks marked ```py are left out: use that for
code that can't run on its own, such as a function's signature.
"""
import builtins
import importlib.util
import os
import re
import sys
import textwrap
from pathlib import Path

import matplotlib
import pytest

BLOCK = re.compile(r"^([ \t]*)```python[ \t]*\n(.*?)^\1```", re.MULTILINE | re.DOTALL)
# A comment that starts with a number, or a list or tuple of numbers.
CLAIM = re.compile(r"^\s*print\(.*\)\s*#\s*([(\[]?-?\d.*)$")

ROOT = Path(__file__).resolve().parents[1]
PAGES = [page for page in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
         if BLOCK.search(page.read_text(encoding="utf-8"))]

# Extras that only install on Python 3.11 and later, or need a separate install.
OPTIONAL = ["braket", "cirq", "graphix", "pennylane", "qiskit_aer"]


def run_examples(text, name="page"):
    """Run the examples of a page, given as Markdown, and check what they print."""
    printed = {}  # line number -> arguments of its first print

    def recording_print(*args, **options):
        printed.setdefault(sys._getframe(1).f_lineno, args)
        builtins.print(*args, **options)

    variables = {"__name__": "docs_example", "print": recording_print}
    for block in BLOCK.finditer(text):
        # Empty lines in front make line numbers in errors those of the page.
        lines_before = text.count("\n", 0, block.start(2))
        code = "\n" * lines_before + textwrap.dedent(block.group(2))
        exec(compile(code, str(name), "exec"), variables)

    for number, line in enumerate(text.split("\n"), start=1):
        claim = CLAIM.match(line)
        if claim and number in printed:
            args = [str(arg) for arg in printed[number]]
            values = {" ".join(args), args[-1]}  # the last one, for print("Pairs:", 4)
            assert any(re.match(re.escape(value) + r"($|[\s:,])", claim[1]) for value in values), (
                f"{name}, line {number} prints {' '.join(args)!r}, but its comment says {claim[1]!r}")


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_examples_work(page, tmp_path, monkeypatch):
    text = page.read_text(encoding="utf-8")
    missing = [module for module in OPTIONAL if importlib.util.find_spec(module) is None
               and re.search(rf"^\s*(from|import) {module}\b", text, re.MULTILINE)]
    if missing:
        # CI installs everything on Python 3.11 and later, so nothing may be skipped there.
        assert not (os.environ.get("CI") and sys.version_info >= (3, 11)), f"{missing} not installed"
        pytest.skip(f"needs {', '.join(missing)}")

    from hdh.passes.external import runner as ext_runner

    saved_registry = dict(ext_runner._REGISTRY)
    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)  # some examples save plots
    try:
        run_examples(text, page.relative_to(ROOT))
    finally:
        ext_runner._REGISTRY.clear()
        ext_runner._REGISTRY.update(saved_registry)
        matplotlib.pyplot.close("all")


class TestRunExamples:
    """Broken examples have to be noticed."""

    def test_blocks_share_variables(self):
        run_examples("```python\nx = 2\n```\ntext\n```python\nprint(x)  # 2\n```\n")

    def test_error_has_the_line_of_the_page(self):
        with pytest.raises(ZeroDivisionError) as error:
            run_examples("# Title\n\n```python\nx = 1\nx / 0\n```\n")
        assert error.traceback[-1].lineno + 1 == 5

    @pytest.mark.parametrize("line", [
        "print(4)  # 5", "print(4)  # 42", "print(4)  # 4.5", "print('Pairs:', 4) # 5",
        "print(2, 1)  # 2 2", "print([4, 3])  # [4, 2]", "print((2.0, 1.0))  # (2.0, 2.0): pairs",
    ])
    def test_wrong_number_in_a_comment(self, line):
        with pytest.raises(AssertionError, match="line 2 prints"):
            run_examples(f"```python\n{line}\n```\n")

    @pytest.mark.parametrize("line", [
        "print(4)  # 4", "print(4)  # 4: pairs per step", "print(4)  # 4 in each run",
        "print('Pairs:', 4) # 4", "print(2, 1)  # 2 1", "print([4, 3])  # [4, 3]",
        "for i in (3, 0): print(i)  # any other comment",
        "print(0.1234)  # about 0.12",
    ])
    def test_right_number_or_no_number(self, line):
        run_examples(f"```python\n{line}\n```\n")

    def test_first_output_of_a_loop(self):
        run_examples("```python\nfor i in (3, 0):\n    print(i)  # 3, then 0\n```\n")

    def test_other_blocks_are_not_run(self):
        run_examples("```py\nno python\n```\n```bash\nfalse\n```\n")
