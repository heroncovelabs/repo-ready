import unittest

from repo_ready.ci_workflow_command_extractor import (
    extractWorkflowCommands,
    frozenCheckCommands,
)

WORKFLOW = """\
jobs:
  test:
    steps:
      - uses: actions/checkout@v4
      - run: pip install pytest
      - name: Lint
        run: |
          ruff check src
          black --check .
      - name: Tests
        run: python -m pytest -q tests  # comment
      - run: pytest -q && mypy src
"""


class TestExtractor(unittest.TestCase):
    def test_extracts_in_order(self) -> None:
        cmds = extractWorkflowCommands(WORKFLOW)
        self.assertEqual(
            [(c.kind, c.command) for c in cmds],
            [
                ("lint", "ruff check src"),
                ("lint", "black --check ."),
                ("pytest", "python -m pytest -q tests"),
                ("pytest", "pytest -q"),
                ("lint", "mypy src"),
            ],
        )

    def test_deterministic(self) -> None:
        self.assertEqual(extractWorkflowCommands(WORKFLOW), extractWorkflowCommands(WORKFLOW))

    def test_skips_nondeterministic(self) -> None:
        text = (
            "steps:\n"
            "  - run: pytest ${{ matrix.args }}\n"
            "  - run: pytest $ARGS\n"
            "  - run: pytest || true\n"
            "  - run: pytest | tee out.txt\n"
            "  - run: pytest > out.txt\n"
        )
        self.assertEqual(extractWorkflowCommands(text), [])

    def test_black_without_check_ignored(self) -> None:
        self.assertEqual(frozenCheckCommands("- run: black .\n"), [])

    def test_python_without_module_ignored(self) -> None:
        self.assertEqual(frozenCheckCommands("- run: python script.py\n"), [])

    def test_line_numbers_and_dedupe(self) -> None:
        cmds = extractWorkflowCommands("a:\n  - run: pytest -q\n  - run: pytest -q\n")
        self.assertEqual(len(cmds), 1)
        self.assertEqual(cmds[0].line, 2)
        self.assertEqual(cmds[0].to_dict()["kind"], "pytest")

    def test_continuation_lines(self) -> None:
        text = "- run: |\n    pytest -q \\\n      tests/unit\n"
        self.assertEqual(frozenCheckCommands(text), ["pytest -q tests/unit"])

    def test_block_ends_at_dedent(self) -> None:
        text = "- run: |\n    echo hi\n  name: x\n- run: flake8 src\n"
        self.assertEqual(frozenCheckCommands(text), ["flake8 src"])

    def test_folded_block_joins_lines(self) -> None:
        text = "- run: >-\n    pytest -q\n    tests/unit\n"
        self.assertEqual(frozenCheckCommands(text), ["pytest -q tests/unit"])

    def test_folded_block_nondeterministic_tail_skipped(self) -> None:
        self.assertEqual(frozenCheckCommands("- run: >\n    pytest\n    || true\n"), [])
        self.assertEqual(frozenCheckCommands("- run: >\n    pytest -q\n    $ARGS\n"), [])

    def test_kind_filter(self) -> None:
        self.assertEqual(frozenCheckCommands(WORKFLOW, "pytest"), ["python -m pytest -q tests", "pytest -q"])

    def test_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            extractWorkflowCommands(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            frozenCheckCommands(WORKFLOW, "other")
        self.assertEqual(extractWorkflowCommands(""), [])

    def test_quoted_value(self) -> None:
        self.assertEqual(frozenCheckCommands('- run: "pylint src"\n'), ["pylint src"])


if __name__ == "__main__":
    unittest.main()
