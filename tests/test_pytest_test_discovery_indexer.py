"""Tests for repo_ready.pytest_test_discovery_indexer."""

from __future__ import annotations

import dataclasses
import textwrap
import unittest

from repo_ready.pytest_test_discovery_indexer import (
    DiscoveredTest,
    DiscoveryIndex,
    SuiteIndex,
    build_discovery_index,
    index_suite,
)


def _suite(source: str, path: str = "tests/test_sample.py") -> SuiteIndex:
    return index_suite(path, textwrap.dedent(source))


def _counts(suite: SuiteIndex) -> list[tuple[str, int, bool]]:
    return [(test.node_id.split("::", 1)[1], test.cases, test.dynamic) for test in suite.tests]


class TestRecords(unittest.TestCase):
    def test_records_are_frozen(self) -> None:
        test = DiscoveredTest(node_id="tests/test_a.py::test_x", line=1, cases=2, dynamic=False)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            test.cases = 3  # type: ignore[misc]

    def test_suite_to_dict(self) -> None:
        suite = _suite(
            """
            import pytest

            @pytest.mark.parametrize("value", [1, 2])
            def test_one(value):
                pass
            """
        )
        self.assertEqual(
            suite.to_dict(),
            {
                "path": "tests/test_sample.py",
                "function_count": 1,
                "case_count": 2,
                "has_dynamic_cases": False,
                "tests": [
                    {
                        "node_id": "tests/test_sample.py::test_one",
                        "line": 5,
                        "cases": 2,
                        "dynamic": False,
                    }
                ],
            },
        )

    def test_empty_index(self) -> None:
        index = build_discovery_index([], {})
        self.assertEqual(index, DiscoveryIndex(modules=(), unmatched_suites=()))
        self.assertEqual(
            index.to_dict(), {"modules": [], "unmatched_suites": [], "uncovered_modules": []}
        )


class TestCollection(unittest.TestCase):
    def test_module_functions(self) -> None:
        suite = _suite(
            """
            def helper():
                pass

            def test_sync():
                pass

            async def test_async():
                pass

            def testcompact():
                pass
            """
        )
        self.assertEqual(
            _counts(suite),
            [("test_sync", 1, False), ("test_async", 1, False), ("testcompact", 1, False)],
        )

    def test_shadowed_definition_counts_once(self) -> None:
        suite = _suite(
            """
            def test_dup():
                pass

            def test_dup():
                pass
            """
        )
        self.assertEqual(suite.function_count, 1)
        self.assertEqual(suite.tests[0].line, 5)

    def test_test_classes_and_nesting(self) -> None:
        suite = _suite(
            """
            class TestOuter:
                def test_a(self):
                    pass

                def helper(self):
                    pass

                class TestInner:
                    def test_b(self):
                        pass

            class Helper:
                def test_ignored(self):
                    pass

            class TestWithInit:
                def __init__(self):
                    pass

                def test_ignored(self):
                    pass
            """
        )
        self.assertEqual(
            _counts(suite),
            [("TestOuter::test_a", 1, False), ("TestOuter::TestInner::test_b", 1, False)],
        )

    def test_unittest_case_collected_regardless_of_name(self) -> None:
        suite = _suite(
            """
            import unittest
            from unittest import TestCase

            class Checks(unittest.TestCase):
                def test_x(self):
                    pass

            class MoreChecks(TestCase):
                def test_y(self):
                    pass
            """
        )
        self.assertEqual(
            [test.node_id for test in suite.tests],
            ["tests/test_sample.py::Checks::test_x", "tests/test_sample.py::MoreChecks::test_y"],
        )

    def test_nested_functions_are_not_collected(self) -> None:
        suite = _suite(
            """
            def test_outer():
                def test_inner():
                    pass

            if True:
                def test_conditional():
                    pass
            """
        )
        self.assertEqual(_counts(suite), [("test_outer", 1, False)])


class TestParametrize(unittest.TestCase):
    def test_literal_argvalues(self) -> None:
        suite = _suite(
            """
            import pytest
            from pytest import mark

            @pytest.mark.parametrize("a", [1, 2, 3])
            def test_list(a):
                pass

            @mark.parametrize("a,b", ((1, 2), (3, 4)))
            def test_tuple(a, b):
                pass

            @pytest.mark.parametrize(argnames="a", argvalues={1, 2, 3, 4})
            def test_keyword_set(a):
                pass

            @pytest.mark.parametrize("a", [pytest.param(1, id="one"), 2])
            def test_param_objects(a):
                pass
            """
        )
        self.assertEqual(
            _counts(suite),
            [
                ("test_list", 3, False),
                ("test_tuple", 2, False),
                ("test_keyword_set", 4, False),
                ("test_param_objects", 2, False),
            ],
        )

    def test_stacked_decorators_multiply(self) -> None:
        suite = _suite(
            """
            import pytest

            @pytest.mark.slow
            @pytest.mark.parametrize("a", [1, 2])
            @pytest.mark.parametrize("b", [1, 2, 3])
            def test_grid(a, b):
                pass
            """
        )
        self.assertEqual(_counts(suite), [("test_grid", 6, False)])
        self.assertEqual(suite.case_count, 6)

    def test_class_parametrize_applies_to_methods(self) -> None:
        suite = _suite(
            """
            import pytest

            @pytest.mark.parametrize("mode", ["public repo", "private repo"])
            class TestModes:
                def test_plain(self, mode):
                    pass

                @pytest.mark.parametrize("n", [1, 2, 3])
                def test_more(self, mode, n):
                    pass
            """
        )
        self.assertEqual(
            _counts(suite), [("TestModes::test_plain", 2, False), ("TestModes::test_more", 6, False)]
        )

    def test_empty_argvalues_yield_zero_cases(self) -> None:
        suite = _suite(
            """
            import pytest

            @pytest.mark.parametrize("a", [])
            def test_none(a):
                pass
            """
        )
        self.assertEqual(_counts(suite), [("test_none", 0, False)])

    def test_dynamic_argvalues_are_lower_bounds(self) -> None:
        suite = _suite(
            """
            import pytest

            CASES = [1, 2]

            @pytest.mark.parametrize("a", CASES)
            def test_name(a):
                pass

            @pytest.mark.parametrize("a", [x for x in range(3)])
            def test_comprehension(a):
                pass

            @pytest.mark.parametrize("a", [*CASES, 3])
            @pytest.mark.parametrize("b", [1, 2])
            def test_starred(a, b):
                pass

            @pytest.mark.parametrize("a")
            def test_missing(a):
                pass
            """
        )
        self.assertEqual(
            _counts(suite),
            [
                ("test_name", 1, True),
                ("test_comprehension", 1, True),
                ("test_starred", 2, True),
                ("test_missing", 1, True),
            ],
        )
        self.assertTrue(suite.has_dynamic_cases)

    def test_unrelated_decorators_ignored(self) -> None:
        suite = _suite(
            """
            import functools
            import pytest

            @functools.lru_cache(maxsize=None)
            @pytest.mark.skipif(False, reason="Graded")
            @parametrize("a", [1, 2])
            def test_other(a):
                pass
            """
        )
        self.assertEqual(_counts(suite), [("test_other", 1, False)])


class TestMapping(unittest.TestCase):
    def setUp(self) -> None:
        self.test_files = {
            "tests/test_parser.py": "def test_a():\n    pass\n\ndef test_b():\n    pass\n",
            "tests\\test_parser_edge.py": (
                "import pytest\n\n@pytest.mark.parametrize('x', [1, 2, 3])\n"
                "def test_edge(x):\n    pass\n"
            ),
            "tests/lexer_test.py": "def test_tokens():\n    pass\n",
            "tests/test_orphan.py": "def test_lonely():\n    pass\n",
            "tests/conftest.py": "def test_not_a_suite():\n    pass\n",
            "tests/helpers.py": "this is not parsed (",
        }

    def test_modules_map_to_suites(self) -> None:
        index = build_discovery_index(
            ["src/pkg/parser.py", " src\\pkg\\lexer.py ", "src/pkg/__init__.py", "src/pkg/unused.py"],
            self.test_files,
        )
        summary = {
            entry.module: ([suite.path for suite in entry.suites], entry.function_count, entry.case_count)
            for entry in index.modules
        }
        self.assertEqual(
            summary,
            {
                "src/pkg/__init__.py": ([], 0, 0),
                "src/pkg/lexer.py": (["tests/lexer_test.py"], 1, 1),
                "src/pkg/parser.py": (["tests/test_parser.py", "tests/test_parser_edge.py"], 3, 5),
                "src/pkg/unused.py": ([], 0, 0),
            },
        )
        self.assertEqual([suite.path for suite in index.unmatched_suites], ["tests/test_orphan.py"])
        self.assertEqual(index.uncovered_modules, ("src/pkg/__init__.py", "src/pkg/unused.py"))
        self.assertEqual(list(index.to_dict()), ["modules", "unmatched_suites", "uncovered_modules"])

    def test_longest_module_key_wins(self) -> None:
        index = build_discovery_index(
            ["src/parser.py", "src/parser_edge.py"], self.test_files
        )
        suites = {entry.module: [suite.path for suite in entry.suites] for entry in index.modules}
        self.assertEqual(suites["src/parser.py"], ["tests/test_parser.py"])
        self.assertEqual(suites["src/parser_edge.py"], ["tests/test_parser_edge.py"])

    def test_package_init_uses_directory_name(self) -> None:
        index = build_discovery_index(
            ["src/orphan/__init__.py"], {"tests/test_orphan.py": "def test_x():\n    pass\n"}
        )
        self.assertEqual(index.modules[0].suites[0].path, "tests/test_orphan.py")
        self.assertTrue(index.modules[0].is_covered)

    def test_duplicate_modules_collapse_and_result_is_deterministic(self) -> None:
        modules = ["src/pkg/parser.py", "src/pkg/parser.py", "src/pkg/lexer.py"]
        first = build_discovery_index(modules, self.test_files)
        second = build_discovery_index(list(reversed(modules)), dict(reversed(self.test_files.items())))
        self.assertEqual(first, second)
        self.assertEqual(len(first.modules), 2)

    def test_accepts_generators(self) -> None:
        index = build_discovery_index((path for path in ["src/lexer.py"]), self.test_files)
        self.assertEqual(index.modules[0].function_count, 1)


class TestInvalidInput(unittest.TestCase):
    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            build_discovery_index("src/a.py", {})
        with self.assertRaises(TypeError):
            build_discovery_index(42, {})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_discovery_index([], [("tests/test_a.py", "")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_discovery_index([None], {})  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            build_discovery_index([], {"tests/test_a.py": b"def test_x(): pass"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            index_suite(3, "")  # type: ignore[arg-type]

    def test_bad_paths(self) -> None:
        for path in ["", "   ", "src/a.txt", "src/.py", ".py", "__init__.py"]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                build_discovery_index([path], {})

    def test_duplicate_normalized_test_paths(self) -> None:
        with self.assertRaises(ValueError):
            build_discovery_index([], {"tests/test_a.py": "", "tests\\test_a.py": ""})

    def test_invalid_python(self) -> None:
        with self.assertRaisesRegex(ValueError, "tests/test_bad.py"):
            index_suite("tests/test_bad.py", "def test_x(:\n")
        with self.assertRaises(ValueError):
            index_suite("tests/test_bad.py", "x = 1\0\n")

    def test_empty_source_is_valid(self) -> None:
        self.assertEqual(index_suite("tests/test_empty.py", "").tests, ())


if __name__ == "__main__":
    unittest.main()
