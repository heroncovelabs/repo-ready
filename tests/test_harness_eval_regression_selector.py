import json
import unittest

from repo_ready.harness_eval_regression_selector import (
    RegressionSelection,
    build_reverse_map,
    normalize_path,
    render_markdown,
    select_regression_tests,
)

IMPORT_MAP = {
    "src/pkg/core.py": [],
    "src/pkg/util.py": ["src/pkg/core.py"],
    "src/pkg/cli.py": ["src/pkg/util.py"],
    "src/pkg/report.py": [],
    "tests/test_core.py": ["src/pkg/core.py"],
    "tests/test_cli.py": ["src/pkg/cli.py"],
    "tests/test_report.py": ["src/pkg/report.py"],
    "tests/test_unfrozen.py": ["src/pkg/core.py"],
}
FROZEN = ["tests/test_core.py", "tests/test_cli.py", "tests/test_report.py"]


class TestNormalizePath(unittest.TestCase):
    def test_normalises_separators_and_dots(self) -> None:
        self.assertEqual(normalize_path("./src\\pkg//core.py "), "src/pkg/core.py")

    def test_rejects_invalid_paths(self) -> None:
        for bad in ("", "   ", "/abs/x.py", "C:/x.py", "../x.py", "src/../../x.py", "./"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_path(bad)

    def test_rejects_non_strings(self) -> None:
        for bad in (None, 3, b"x.py"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_path(bad)


class TestBuildReverseMap(unittest.TestCase):
    def test_inverts_and_ignores_self_imports(self) -> None:
        reverse = build_reverse_map({"a.py": ["b.py", "a.py"], "./c.py": ["b.py"]})
        self.assertEqual(reverse, {"b.py": frozenset({"a.py", "c.py"})})

    def test_rejects_bad_shapes(self) -> None:
        with self.assertRaises(TypeError):
            build_reverse_map([("a.py", ["b.py"])])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_reverse_map({"a.py": "b.py"})
        with self.assertRaises(ValueError):
            build_reverse_map({"a.py": ["../b.py"]})


class TestSelectRegressionTests(unittest.TestCase):
    def test_transitive_dependents_are_selected(self) -> None:
        result = select_regression_tests(["src/pkg/core.py"], IMPORT_MAP, FROZEN)
        self.assertEqual(result.selected, ("tests/test_cli.py", "tests/test_core.py"))
        self.assertEqual(
            dict(result.reasons),
            {"tests/test_cli.py": ("src/pkg/core.py",), "tests/test_core.py": ("src/pkg/core.py",)},
        )
        self.assertFalse(result.full_run)
        self.assertEqual(result.unmapped, ())
        self.assertEqual(result.total_frozen, 3)

    def test_unfrozen_tests_are_never_selected(self) -> None:
        result = select_regression_tests(["tests/test_unfrozen.py"], IMPORT_MAP, FROZEN)
        self.assertEqual(result.selected, ())

    def test_leaf_change_selects_only_its_dependents(self) -> None:
        result = select_regression_tests(["src/pkg/cli.py"], IMPORT_MAP, FROZEN)
        self.assertEqual(result.selected, ("tests/test_cli.py",))

    def test_changed_frozen_test_is_selected_even_if_unmapped(self) -> None:
        result = select_regression_tests(["tests/test_report.py"], {}, FROZEN)
        self.assertEqual(result.selected, ("tests/test_report.py",))
        self.assertEqual(result.unmapped, ())

    def test_multiple_changes_merge_reasons(self) -> None:
        result = select_regression_tests(
            ["src/pkg/util.py", "src/pkg/cli.py", "src/pkg/report.py"], IMPORT_MAP, FROZEN
        )
        self.assertEqual(
            dict(result.reasons),
            {
                "tests/test_cli.py": ("src/pkg/cli.py", "src/pkg/util.py"),
                "tests/test_report.py": ("src/pkg/report.py",),
            },
        )

    def test_unmapped_paths_are_reported(self) -> None:
        result = select_regression_tests(["docs/guide.md", "src/pkg/core.py"], IMPORT_MAP, FROZEN)
        self.assertEqual(result.unmapped, ("docs/guide.md",))
        self.assertIn("tests/test_core.py", result.selected)

    def test_import_target_only_paths_are_known(self) -> None:
        result = select_regression_tests(["vendor/lib.py"], {"tests/test_core.py": ["vendor/lib.py"]}, FROZEN)
        self.assertEqual(result.selected, ("tests/test_core.py",))
        self.assertEqual(result.unmapped, ())

    def test_full_run_trigger_selects_everything(self) -> None:
        result = select_regression_tests(["tests/conftest.py"], IMPORT_MAP, FROZEN)
        self.assertTrue(result.full_run)
        self.assertEqual(result.selected, tuple(sorted(FROZEN)))
        self.assertEqual(dict(result.reasons)["tests/test_core.py"], ("tests/conftest.py",))

    def test_custom_full_run_triggers(self) -> None:
        result = select_regression_tests(["pyproject.toml"], IMPORT_MAP, FROZEN, full_run_triggers=["Makefile"])
        self.assertFalse(result.full_run)
        self.assertEqual(result.unmapped, ("pyproject.toml",))
        result = select_regression_tests(["Makefile"], IMPORT_MAP, FROZEN, full_run_triggers=["Makefile"])
        self.assertTrue(result.full_run)

    def test_cycles_terminate(self) -> None:
        cyclic = {"a.py": ["b.py"], "b.py": ["a.py"], "tests/test_a.py": ["a.py"]}
        result = select_regression_tests(["b.py"], cyclic, ["tests/test_a.py"])
        self.assertEqual(result.selected, ("tests/test_a.py",))

    def test_empty_inputs(self) -> None:
        result = select_regression_tests([], {}, [])
        self.assertEqual(result, RegressionSelection((), (), (), False, 0))

    def test_deterministic_regardless_of_input_order(self) -> None:
        changed = ["src/pkg/report.py", "src/pkg/core.py", "./src/pkg/core.py"]
        first = select_regression_tests(changed, IMPORT_MAP, FROZEN)
        second = select_regression_tests(
            list(reversed(changed)), dict(reversed(list(IMPORT_MAP.items()))), list(reversed(FROZEN))
        )
        self.assertEqual(first, second)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            select_regression_tests("src/pkg/core.py", IMPORT_MAP, FROZEN)
        with self.assertRaises(TypeError):
            select_regression_tests(["src/pkg/core.py"], IMPORT_MAP, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_regression_tests(["a.py"], IMPORT_MAP, FROZEN, full_run_triggers="conftest.py")
        with self.assertRaises(ValueError):
            select_regression_tests(["a.py"], IMPORT_MAP, FROZEN, full_run_triggers=[""])
        with self.assertRaises(ValueError):
            select_regression_tests(["/etc/passwd"], IMPORT_MAP, FROZEN)
        with self.assertRaises(ValueError):
            select_regression_tests(["a.py"], IMPORT_MAP, ["../tests/test_x.py"])


class TestOutputs(unittest.TestCase):
    def test_to_dict_is_json_serialisable(self) -> None:
        result = select_regression_tests(["src/pkg/util.py", "notes.txt"], IMPORT_MAP, FROZEN)
        payload = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(
            payload,
            {
                "selected": ["tests/test_cli.py"],
                "reasons": {"tests/test_cli.py": ["src/pkg/util.py"]},
                "unmapped": ["notes.txt"],
                "full_run": False,
                "total_frozen": 3,
            },
        )

    def test_render_markdown(self) -> None:
        result = select_regression_tests(["src/pkg/util.py", "notes.txt"], IMPORT_MAP, FROZEN)
        text = render_markdown(result)
        self.assertIn("Selected 1 of 3 frozen regression tests.", text)
        self.assertIn("- `tests/test_cli.py` (changed: `src/pkg/util.py`)", text)
        self.assertIn("- `notes.txt`", text)
        self.assertNotIn("full-run trigger", text)
        self.assertTrue(text.endswith("-- The Ormas team\n"))

    def test_render_markdown_full_run(self) -> None:
        text = render_markdown(select_regression_tests(["conftest.py"], IMPORT_MAP, FROZEN))
        self.assertIn("every frozen regression test is selected", text)
        self.assertEqual(text, render_markdown(select_regression_tests(["conftest.py"], IMPORT_MAP, FROZEN)))


if __name__ == "__main__":
    unittest.main()
