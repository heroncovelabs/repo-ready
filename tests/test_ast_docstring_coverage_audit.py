"""Tests for repo_ready.ast_docstring_coverage_audit.

Fixtures use only the approved terminology: a repository is a public repo or
a private repo, and a review-backed job is Graded.  Maintained by The Ormas
team.
"""

from __future__ import annotations

import dataclasses
import json
import unittest

from repo_ready.ast_docstring_coverage_audit import (
    PRIORITIES,
    PROTOCOL_METHODS,
    FunctionCoverage,
    ModuleCoverage,
    auditDocstringCoverage,
    audit_docstring_coverage,
)

MODULE_KEYS = {
    "path",
    "module",
    "rank",
    "public_functions",
    "documented_functions",
    "annotated_functions",
    "fully_documented_functions",
    "missing_docstrings",
    "missing_annotations",
    "docstring_coverage",
    "annotation_coverage",
    "combined_coverage",
    "hardening_score",
    "hardening_priority",
}

TOTALS_KEYS = {
    "modules",
    "public_functions",
    "documented_functions",
    "annotated_functions",
    "fully_documented_functions",
    "missing_docstrings",
    "missing_annotations",
    "docstring_coverage",
    "annotation_coverage",
    "combined_coverage",
}


def module_of(report: dict, path: str) -> dict:
    """Return the module entry for ``path`` from an audit report."""
    for entry in report["modules"]:
        if entry["path"] == path:
            return entry
    raise AssertionError(f"module {path!r} missing from report")


def audit_one(source: str, path: str = "pkg/mod.py") -> dict:
    """Audit a single module and return its entry."""
    return module_of(auditDocstringCoverage({path: source}), path)


class TestPublicApi(unittest.TestCase):
    """Exported names, constants and record shapes."""

    def test_priorities_cover_every_grade(self) -> None:
        self.assertEqual(PRIORITIES, ("none", "low", "medium", "high"))

    def test_protocol_methods_are_dunders(self) -> None:
        self.assertIn("__init__", PROTOCOL_METHODS)
        self.assertIn("__repr__", PROTOCOL_METHODS)
        for name in PROTOCOL_METHODS:
            self.assertTrue(name.startswith("__") and name.endswith("__"), name)

    def test_snake_case_alias(self) -> None:
        self.assertIs(audit_docstring_coverage, auditDocstringCoverage)

    def test_report_has_exact_top_level_keys(self) -> None:
        report = auditDocstringCoverage({})
        self.assertEqual(set(report), {"modules", "parse_errors", "totals", "ok"})

    def test_module_entry_has_exact_keys(self) -> None:
        entry = auditDocstringCoverage({"m.py": "def f() -> None:\n    pass\n"})["modules"][0]
        self.assertEqual(set(entry), MODULE_KEYS)

    def test_totals_has_exact_keys(self) -> None:
        totals = auditDocstringCoverage({})["totals"]
        self.assertEqual(set(totals), TOTALS_KEYS)

    def test_report_is_json_serializable(self) -> None:
        report = auditDocstringCoverage(
            {"pkg/mod.py": "def f(a: int) -> int:\n    return a\n"}
        )
        self.assertEqual(json.loads(json.dumps(report)), report)

    def test_function_coverage_record_is_frozen(self) -> None:
        record = FunctionCoverage(name="f", has_docstring=True, is_annotated=False, line=3)
        self.assertEqual(
            record.to_dict(),
            {"name": "f", "has_docstring": True, "is_annotated": False, "line": 3},
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.name = "g"  # type: ignore[misc]

    def test_module_coverage_record_defaults(self) -> None:
        module = ModuleCoverage(path="m.py", module="m", rank=1, functions=())
        self.assertEqual(module.public_functions, 0)
        self.assertEqual(module.docstring_coverage, 1.0)
        self.assertEqual(module.annotation_coverage, 1.0)
        self.assertEqual(module.combined_coverage, 1.0)
        self.assertEqual(module.hardening_score, 0.0)
        self.assertEqual(module.hardening_priority, "none")
        self.assertFalse(module.needs_hardening)
        self.assertEqual(module.excused, frozenset())


class TestEmptyAndCleanInputs(unittest.TestCase):
    """No findings for empty, clean or non-Python inputs."""

    def test_empty_mapping(self) -> None:
        self.assertEqual(
            auditDocstringCoverage({}),
            {
                "modules": [],
                "parse_errors": [],
                "totals": {
                    "modules": 0,
                    "public_functions": 0,
                    "documented_functions": 0,
                    "annotated_functions": 0,
                    "fully_documented_functions": 0,
                    "missing_docstrings": 0,
                    "missing_annotations": 0,
                    "docstring_coverage": 1.0,
                    "annotation_coverage": 1.0,
                    "combined_coverage": 1.0,
                },
                "ok": True,
            },
        )

    def test_fully_covered_module_is_ok(self) -> None:
        report = auditDocstringCoverage(
            {
                "pkg/core.py": (
                    '"""Core helpers."""\n\n'
                    "def add(a: int, b: int) -> int:\n"
                    '    """Return the sum."""\n'
                    "    return a + b\n"
                )
            }
        )
        self.assertTrue(report["ok"])
        self.assertEqual(report["parse_errors"], [])
        entry = report["modules"][0]
        self.assertEqual(entry["rank"], 1)
        self.assertEqual(entry["public_functions"], 1)
        self.assertEqual(entry["documented_functions"], 1)
        self.assertEqual(entry["annotated_functions"], 1)
        self.assertEqual(entry["fully_documented_functions"], 1)
        self.assertEqual(entry["missing_docstrings"], [])
        self.assertEqual(entry["missing_annotations"], [])
        self.assertEqual(entry["docstring_coverage"], 1.0)
        self.assertEqual(entry["annotation_coverage"], 1.0)
        self.assertEqual(entry["combined_coverage"], 1.0)
        self.assertEqual(entry["hardening_score"], 0.0)
        self.assertEqual(entry["hardening_priority"], "none")

    def test_module_without_functions_is_clean(self) -> None:
        entry = audit_one("VALUE = 1\nclass Empty:\n    pass\n")
        self.assertEqual(entry["public_functions"], 0)
        self.assertEqual(entry["docstring_coverage"], 1.0)
        self.assertEqual(entry["combined_coverage"], 1.0)
        self.assertEqual(entry["hardening_score"], 0.0)
        self.assertEqual(entry["hardening_priority"], "none")

    def test_non_python_and_stub_files_are_ignored(self) -> None:
        report = auditDocstringCoverage(
            {
                "README.md": "def not_python():\n    pass\n",
                "notes.txt": "def also_not():\n    pass\n",
                "pkg/mod.pyi": "def stub() -> None: ...\n",
            }
        )
        self.assertEqual(report["modules"], [])
        self.assertEqual(report["parse_errors"], [])
        self.assertTrue(report["ok"])

    def test_test_directories_are_ignored(self) -> None:
        report = auditDocstringCoverage(
            {
                "tests/test_core.py": "def test_x():\n    pass\n",
                "test/helper.py": "def helper():\n    pass\n",
                "pkg/tests/conftest.py": "def build():\n    pass\n",
                "pkg/__pycache__/gen.py": "def gen():\n    pass\n",
            }
        )
        self.assertEqual(report["modules"], [])
        self.assertTrue(report["ok"])

    def test_test_directory_segment_only_matches_whole_names(self) -> None:
        report = auditDocstringCoverage(
            {"pkg/testsuite/mod.py": "def f() -> None:\n    pass\n"}
        )
        self.assertEqual([m["path"] for m in report["modules"]], ["pkg/testsuite/mod.py"])

    def test_private_and_nested_functions_are_not_counted(self) -> None:
        source = (
            "def _private():\n"
            "    pass\n\n"
            "def outer() -> None:\n"
            '    """Outer."""\n'
            "    def inner():\n"
            "        pass\n"
            "    class Hidden:\n"
            "        def method(self):\n"
            "            pass\n"
            "    lambda x: x\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["public_functions"], 1)
        self.assertEqual(entry["missing_docstrings"], [])
        self.assertEqual(entry["missing_annotations"], [])

    def test_top_level_private_helpers_have_no_effect(self) -> None:
        entry = audit_one("def _helper(x):\n    return x\n")
        self.assertEqual(entry["public_functions"], 0)
        self.assertEqual(entry["hardening_score"], 0.0)


class TestDocstringDetection(unittest.TestCase):
    """What counts as a docstring."""

    def test_single_and_triple_quoted_docstrings(self) -> None:
        for literal in ("'Single.'", '"""Triple."""', "'''Another.'''"):
            with self.subTest(literal=literal):
                entry = audit_one(f"def f() -> None:\n    {literal}\n")
                self.assertEqual(entry["documented_functions"], 1)
                self.assertEqual(entry["missing_docstrings"], [])

    def test_missing_docstring(self) -> None:
        entry = audit_one("def f() -> None:\n    return None\n")
        self.assertEqual(entry["documented_functions"], 0)
        self.assertEqual(entry["missing_docstrings"], ["f"])

    def test_blank_docstring_counts_as_missing(self) -> None:
        for literal in ('""', '"   "', "'''\n\n'''"):
            with self.subTest(literal=literal):
                entry = audit_one(f"def f() -> None:\n    {literal}\n")
                self.assertEqual(entry["missing_docstrings"], ["f"])

    def test_implicitly_concatenated_docstring(self) -> None:
        entry = audit_one("def f() -> None:\n    'first ' 'second'\n")
        self.assertEqual(entry["documented_functions"], 1)

    def test_docstring_after_another_statement_does_not_count(self) -> None:
        entry = audit_one('def f() -> None:\n    x = 1\n    "late"\n')
        self.assertEqual(entry["missing_docstrings"], ["f"])

    def test_comment_is_not_a_docstring(self) -> None:
        entry = audit_one("def f() -> None:\n    # documented in prose\n    pass\n")
        self.assertEqual(entry["missing_docstrings"], ["f"])

    def test_async_function_is_checked(self) -> None:
        entry = audit_one("async def fetch(url: str) -> bytes:\n    return b''\n")
        self.assertEqual(entry["public_functions"], 1)
        self.assertEqual(entry["missing_docstrings"], ["fetch"])
        self.assertEqual(entry["annotated_functions"], 1)

    def test_async_generator_is_checked(self) -> None:
        entry = audit_one(
            "async def stream():\n"
            '    """Yield nothing."""\n'
            "    if False:\n"
            "        yield 1\n"
        )
        self.assertEqual(entry["annotated_functions"], 0)
        self.assertEqual(entry["missing_annotations"], ["stream"])

    def test_duplicate_module_level_names_are_both_counted(self) -> None:
        source = (
            'def f() -> None:\n    """First."""\n\n'
            "def f():\n    pass\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["public_functions"], 2)
        self.assertEqual(entry["missing_docstrings"], ["f"])
        self.assertEqual(entry["missing_annotations"], ["f"])


class TestAnnotationDetection(unittest.TestCase):
    """What counts as a complete annotation."""

    def test_return_annotation_required(self) -> None:
        entry = audit_one('def f(a: int):\n    """Doc."""\n    return a\n')
        self.assertEqual(entry["annotated_functions"], 0)
        self.assertEqual(entry["missing_annotations"], ["f"])
        self.assertEqual(entry["missing_docstrings"], [])

    def test_parameter_annotation_required(self) -> None:
        entry = audit_one('def f(a: int, b) -> int:\n    """Doc."""\n')
        self.assertEqual(entry["missing_annotations"], ["f"])

    def test_keyword_only_parameter_is_counted(self) -> None:
        source = 'def f(a: int, *, b: int, c) -> None:\n    """Doc."""\n'
        entry = audit_one(source)
        self.assertEqual(entry["missing_annotations"], ["f"])
        source = 'def f(a: int, *, b: int, c: str) -> None:\n    """Doc."""\n'
        self.assertEqual(audit_one(source)["annotated_functions"], 1)

    def test_positional_only_parameters_are_counted(self) -> None:
        source = 'def f(a: int, /, b: int) -> None:\n    """Doc."""\n'
        self.assertEqual(audit_one(source)["annotated_functions"], 1)
        source = 'def f(a, /, b: int) -> None:\n    """Doc."""\n'
        self.assertEqual(audit_one(source)["missing_annotations"], ["f"])

    def test_varargs_and_kwargs_must_be_annotated(self) -> None:
        cases = {
            'def f(*args) -> None:\n    """Doc."""\n': ["f"],
            'def f(**kwargs) -> None:\n    """Doc."""\n': ["f"],
            'def f(*args: int, **kwargs: str) -> None:\n    """Doc."""\n': [],
            'def f(*args: int, **kwargs) -> None:\n    """Doc."""\n': ["f"],
        }
        for source, missing in cases.items():
            with self.subTest(source=source):
                self.assertEqual(audit_one(source)["missing_annotations"], missing)

    def test_self_and_cls_are_not_exempt(self) -> None:
        source = (
            "class Parser:\n"
            "    def parse(self, text: str) -> list[str]:\n"
            '        """Split text."""\n'
            "        return text.split()\n\n"
            "    @classmethod\n"
            "    def build(cls) -> 'Parser':\n"
            '        """Create one."""\n'
            "        return cls()\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["public_functions"], 2)
        self.assertEqual(entry["missing_annotations"], ["Parser.parse", "Parser.build"])
        self.assertEqual(entry["missing_docstrings"], [])

    def test_annotated_methods_are_complete(self) -> None:
        source = (
            "class Parser:\n"
            "    def parse(self: 'Parser', text: str) -> list[str]:\n"
            '        """Split text."""\n'
            "        return text.split()\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["annotated_functions"], 1)
        self.assertEqual(entry["missing_annotations"], [])

    def test_none_return_annotation_is_present(self) -> None:
        entry = audit_one('def f() -> None:\n    """Doc."""\n    return None\n')
        self.assertEqual(entry["annotated_functions"], 1)
        self.assertEqual(entry["missing_annotations"], [])

    def test_string_annotations_are_present(self) -> None:
        source = 'def f(a: "int") -> "list[int]":\n    """Doc."""\n'
        self.assertEqual(audit_one(source)["annotated_functions"], 1)

    def test_default_values_do_not_replace_annotations(self) -> None:
        source = 'def f(a=1, b: int = 2) -> int:\n    """Doc."""\n'
        self.assertEqual(audit_one(source)["missing_annotations"], ["f"])

    def test_type_comments_are_ignored(self) -> None:
        source = (
            "def f(a, b):\n"
            "    # type: (int, int) -> int\n"
            '    """Doc."""\n'
            "    return a + b\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["annotated_functions"], 0)
        self.assertEqual(entry["missing_annotations"], ["f"])

    def test_type_parameters_do_not_change_the_result(self) -> None:
        source = 'def first[T](items: list[T]) -> T:\n    """Return the first item."""\n'
        entry = audit_one(source)
        self.assertEqual(entry["annotated_functions"], 1)
        self.assertEqual(entry["public_functions"], 1)

    def test_future_annotations_import_is_ignored(self) -> None:
        source = (
            "from __future__ import annotations\n\n"
            'def f(a: "int") -> "int":\n    """Doc."""\n    return a\n'
        )
        self.assertEqual(audit_one(source)["annotated_functions"], 1)

    def test_overloads_are_all_counted(self) -> None:
        source = (
            "from typing import overload\n\n"
            "@overload\n"
            "def f(a: int) -> int: ...\n\n"
            "@overload\n"
            "def f(a: str) -> str: ...\n\n"
            "def f(a):\n"
            '    """Dispatch."""\n'
            "    return a\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["public_functions"], 3)
        self.assertEqual(entry["missing_docstrings"], ["f", "f"])
        self.assertEqual(entry["missing_annotations"], ["f"])

    def test_decorated_function_keeps_its_name(self) -> None:
        source = (
            "import functools\n\n"
            "@functools.lru_cache\n"
            "def cached(x):\n"
            '    """Cache x."""\n'
            "    return x\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["missing_annotations"], ["cached"])


class TestCoverageArithmetic(unittest.TestCase):
    """Counts, ratios, scores and priorities."""

    def test_partial_module(self) -> None:
        source = (
            'def untested_doc(a: int, b: int) -> int:\n'
            '    """Both annotations, no docstring problem."""\n'
            "    return a + b\n\n"
            "def untested_types(a, b):\n"
            '    """Types missing."""\n'
            "    return a + b\n\n"
            "def complete(a: int) -> int:\n"
            '    """Everything present."""\n'
            "    return a\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["public_functions"], 3)
        self.assertEqual(entry["documented_functions"], 3)
        self.assertEqual(entry["annotated_functions"], 2)
        self.assertEqual(entry["fully_documented_functions"], 2)
        self.assertEqual(entry["missing_docstrings"], [])
        self.assertEqual(entry["missing_annotations"], ["untested_types"])
        self.assertEqual(entry["docstring_coverage"], 1.0)
        self.assertEqual(entry["annotation_coverage"], 0.6667)
        self.assertEqual(entry["combined_coverage"], 0.8333)
        self.assertEqual(entry["hardening_score"], 13.3)
        self.assertEqual(entry["hardening_priority"], "low")

    def test_score_weights_docstrings_above_annotations(self) -> None:
        missing_docstring = audit_one('def f(x: int) -> int:\n    return x\n')
        self.assertEqual(missing_docstring["hardening_score"], 60.0)
        self.assertEqual(missing_docstring["hardening_priority"], "high")
        missing_annotation = audit_one('def f(x) -> int:\n    """Doc."""\n    return x\n')
        self.assertEqual(missing_annotation["missing_annotations"], ["f"])
        self.assertEqual(missing_annotation["hardening_score"], 40.0)
        self.assertEqual(missing_annotation["hardening_priority"], "medium")

    def test_score_is_zero_for_a_fully_documented_module(self) -> None:
        entry = audit_one('def f(x: int) -> int:\n    """Doc."""\n    return x\n')
        self.assertEqual(entry["hardening_score"], 0.0)
        self.assertEqual(entry["hardening_priority"], "none")

    def test_missing_both_is_full_score(self) -> None:
        entry = audit_one("def f(x):\n    return x\n")
        self.assertEqual(entry["missing_docstrings"], ["f"])
        self.assertEqual(entry["missing_annotations"], ["f"])
        self.assertEqual(entry["docstring_coverage"], 0.0)
        self.assertEqual(entry["annotation_coverage"], 0.0)
        self.assertEqual(entry["combined_coverage"], 0.0)
        self.assertEqual(entry["hardening_score"], 100.0)
        self.assertEqual(entry["hardening_priority"], "high")

    def test_missing_lists_keep_source_order(self) -> None:
        source = (
            "def zed() -> None:\n    pass\n\n"
            "def alpha() -> None:\n    pass\n\n"
            "def mike() -> None:\n    pass\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["missing_docstrings"], ["zed", "alpha", "mike"])

    def test_priority_thresholds(self) -> None:
        documented = '\ndef ok{i}(a: int) -> int:\n    """Doc."""\n    return a\n'

        def module(failing: str, good: int) -> dict:
            return audit_one(failing + "".join(documented.format(i=i) for i in range(good)))

        # One missing annotation out of five: 100 * 2 / 25 = 8.0 -> low.
        only_annotation = module('def bad(a: int, b) -> int:\n    """Doc."""\n', 4)
        self.assertEqual(only_annotation["hardening_score"], 8.0)
        self.assertEqual(only_annotation["hardening_priority"], "low")
        # One missing docstring out of five: 100 * 3 / 25 = 12.0 -> low.
        only_docstring = module("def bad(a: int) -> int:\n    return a\n", 4)
        self.assertEqual(only_docstring["hardening_score"], 12.0)
        self.assertEqual(only_docstring["hardening_priority"], "low")
        # Ten missing annotations spread over fifty functions: 100 * 20 / 250 = 8.0 -> low.
        spread = "".join(
            'def bad{i}(a: int, b) -> int:\n    """Doc."""\n'.format(i=i) for i in range(10)
        ) + "".join(documented.format(i=i) for i in range(40))
        spread_entry = audit_one(spread)
        self.assertEqual(spread_entry["hardening_score"], 8.0)
        self.assertEqual(spread_entry["hardening_priority"], "low")
        # One function missing both facets out of five: 100 * 5 / 25 = 20.0 -> medium.
        boundary = module("def bad(a):\n    pass\n", 4)
        self.assertEqual(boundary["hardening_score"], 20.0)
        self.assertEqual(boundary["hardening_priority"], "medium")
        # Three functions missing annotations out of four: 100 * 6 / 20 = 30.0 -> medium.
        medium = audit_one(
            'def a(x) -> int:\n    """Doc."""\n'
            '\ndef b(x) -> int:\n    """Doc."""\n'
            '\ndef c(x) -> int:\n    """Doc."""\n'
            '\ndef d(x: int) -> int:\n    """Doc."""\n'
        )
        self.assertEqual(medium["hardening_score"], 30.0)
        self.assertEqual(medium["hardening_priority"], "medium")
        # Two functions missing docstrings out of five: 100 * 6 / 25 = 24.0 -> medium.
        doc_gap = module(
            "def a(x: int) -> int:\n    return x\n\ndef b(x: int) -> int:\n    return x\n", 3
        )
        self.assertEqual(doc_gap["hardening_score"], 24.0)
        self.assertEqual(doc_gap["hardening_priority"], "medium")
        # Half of a module entirely uncovered: 100 * 5 / 10 = 50.0 -> high.
        half_bare = audit_one(
            "def a(x):\n    pass\n\ndef b(x):\n    pass\n"
            '\ndef c(x: int) -> int:\n    """Doc."""\n    return x\n'
            '\ndef d(x: int) -> int:\n    """Doc."""\n    return x\n'
        )
        self.assertEqual(half_bare["hardening_score"], 50.0)
        self.assertEqual(half_bare["hardening_priority"], "high")
        # Every function uncovered is the maximum score.
        full_gap = audit_one("def a(x):\n    pass\n")
        self.assertEqual(full_gap["hardening_score"], 100.0)
        self.assertEqual(full_gap["hardening_priority"], "high")

    def test_every_grade_is_reachable(self) -> None:
        sources = {
            "high.py": "def f(x):\n    pass\n",
            "medium.py": (
                "def bad(x) -> int:\n    pass\n"
                '\ndef ok(x: int) -> int:\n    """Doc."""\n    return x\n'
                '\ndef more(x: int) -> int:\n    """Doc."""\n    return x\n'
            ),
            "low.py": (
                'def f(x) -> int:\n    """Doc."""\n    return x\n'
                '\ndef g(x: int) -> int:\n    """Doc."""\n    return x\n'
                '\ndef h(x: int) -> int:\n    """Doc."""\n    return x\n'
            ),
            "none.py": 'def f(x: int) -> int:\n    """Doc."""\n    return x\n',
        }
        report = auditDocstringCoverage(sources)
        grades = {m["path"]: m["hardening_priority"] for m in report["modules"]}
        self.assertEqual(
            grades,
            {"high.py": "high", "medium.py": "medium", "low.py": "low", "none.py": "none"},
        )
        self.assertEqual(module_of(report, "medium.py")["hardening_score"], 33.3)
        self.assertEqual(module_of(report, "low.py")["hardening_score"], 13.3)

    def test_totals_are_pooled_across_modules(self) -> None:
        report = auditDocstringCoverage(
            {
                "one.py": (
                    'def a(x: int) -> int:\n    """Doc."""\n    return x\n\n'
                    'def b(x: int) -> int:\n    """Doc."""\n    return x\n'
                ),
                "two.py": (
                    'def c(x: int) -> int:\n    """Doc."""\n    return x\n'
                    '\ndef d(x) -> int:\n    """Doc."""\n    return x\n'
                ),
            }
        )
        totals = report["totals"]
        self.assertEqual(totals["modules"], 2)
        self.assertEqual(totals["public_functions"], 4)
        self.assertEqual(totals["documented_functions"], 4)
        self.assertEqual(totals["annotated_functions"], 3)
        self.assertEqual(totals["fully_documented_functions"], 3)
        self.assertEqual(totals["missing_docstrings"], 0)
        self.assertEqual(totals["missing_annotations"], 1)
        self.assertEqual(totals["docstring_coverage"], 1.0)
        self.assertEqual(totals["annotation_coverage"], 0.75)
        self.assertEqual(totals["combined_coverage"], 0.875)

    def test_ok_requires_no_findings_and_no_parse_errors(self) -> None:
        clean = auditDocstringCoverage(
            {"a.py": 'def f(x: int) -> int:\n    """Doc."""\n    return x\n'}
        )
        self.assertTrue(clean["ok"])
        dirty = auditDocstringCoverage({"a.py": "def f(x: int) -> int:\n    return x\n"})
        self.assertFalse(dirty["ok"])
        broken = auditDocstringCoverage(
            {
                "a.py": 'def f(x: int) -> int:\n    """Doc."""\n    return x\n',
                "b.py": "def broken(:\n",
            }
        )
        self.assertFalse(broken["ok"])


class TestRanking(unittest.TestCase):
    """Modules are ordered from the highest hardening need down."""

    def test_highest_score_first(self) -> None:
        report = auditDocstringCoverage(
            {
                "clean.py": 'def f(x: int) -> int:\n    """Doc."""\n    return x\n',
                "medium.py": 'def f(x: int) -> int:\n    return x\n',
                "high.py": "def f(x):\n    pass\n",
            }
        )
        self.assertEqual(
            [(m["rank"], m["path"], m["hardening_score"]) for m in report["modules"]],
            [(1, "high.py", 100.0), (2, "medium.py", 60.0), (3, "clean.py", 0.0)],
        )
        self.assertEqual(
            [m["path"] for m in report["modules"]], ["high.py", "medium.py", "clean.py"]
        )

    def test_equal_score_puts_smaller_module_first(self) -> None:
        report = auditDocstringCoverage(
            {
                "big.py": "def a(x):\n    pass\n\ndef b(x):\n    pass\n",
                "small.py": "def a(x):\n    pass\n",
            }
        )
        self.assertEqual(
            [(m["path"], m["rank"]) for m in report["modules"]],
            [("small.py", 1), ("big.py", 2)],
        )

    def test_equal_score_and_size_is_broken_by_path(self) -> None:
        report = auditDocstringCoverage(
            {
                "zeta/mod.py": "def f(x):\n    pass\n",
                "alpha/mod.py": "def f(x):\n    pass\n",
                "beta/mod.py": "def f(x):\n    pass\n",
            }
        )
        self.assertEqual(
            [(m["path"], m["rank"]) for m in report["modules"]],
            [("alpha/mod.py", 1), ("beta/mod.py", 2), ("zeta/mod.py", 3)],
        )

    def test_ranking_is_independent_of_input_order(self) -> None:
        sources = {
            "a.py": "def f(x):\n    pass\n",
            "b.py": 'def f(x: int) -> int:\n    """Doc."""\n    return x\n',
            "c.py": 'def f(x: int) -> int:\n    return x\n',
            "d.py": "def f():\n    pass\n",
        }
        forward = auditDocstringCoverage(sources)
        reverse = auditDocstringCoverage(dict(reversed(list(sources.items()))))
        self.assertEqual(forward, reverse)

    def test_ranks_are_consecutive_from_one(self) -> None:
        report = auditDocstringCoverage(
            {f"m{i}.py": "def f(x):\n    pass\n" for i in range(5)}
        )
        self.assertEqual([m["rank"] for m in report["modules"]], [1, 2, 3, 4, 5])

    def test_empty_module_ranking(self) -> None:
        report = auditDocstringCoverage({"empty.py": "X = 1\n"})
        self.assertEqual(report["modules"][0]["rank"], 1)
        self.assertEqual(report["modules"][0]["hardening_score"], 0.0)


class TestModuleIdentity(unittest.TestCase):
    """Paths are normalized and module names derived from them."""

    def test_backslashes_and_dot_segments(self) -> None:
        report = auditDocstringCoverage(
            {
                ".\\src\\pkg\\util.py": 'def f() -> None:\n    """Doc."""\n',
                "./src/pkg/other.py": 'def g() -> None:\n    """Doc."""\n',
                "src//pkg/./third.py": 'def h() -> None:\n    """Doc."""\n',
            }
        )
        self.assertEqual(
            {m["path"] for m in report["modules"]},
            {"src/pkg/util.py", "src/pkg/other.py", "src/pkg/third.py"},
        )
        self.assertEqual(
            {m["module"] for m in report["modules"]},
            {"pkg.util", "pkg.other", "pkg.third"},
        )

    def test_leading_src_or_lib_is_dropped(self) -> None:
        report = auditDocstringCoverage(
            {
                "src/pkg/__init__.py": 'def f() -> None:\n    """Doc."""\n',
                "src/pkg/util.py": 'def f() -> None:\n    """Doc."""\n',
                "lib/other/core.py": 'def f() -> None:\n    """Doc."""\n',
                "toplevel.py": 'def f() -> None:\n    """Doc."""\n',
            }
        )
        modules = {m["path"]: m["module"] for m in report["modules"]}
        self.assertEqual(
            modules,
            {
                "src/pkg/__init__.py": "pkg",
                "src/pkg/util.py": "pkg.util",
                "lib/other/core.py": "other.core",
                "toplevel.py": "toplevel",
            },
        )

    def test_bytes_source_is_decoded(self) -> None:
        source = 'def f(x: int) -> int:\n    """Doc."""\n    return x\n'.encode("utf-8")
        report = auditDocstringCoverage({"pkg/mod.py": source})
        self.assertTrue(report["ok"])
        self.assertEqual(report["modules"][0]["public_functions"], 1)

    def test_byte_order_mark_is_ignored(self) -> None:
        source = "\ufeff" + 'def f(x: int) -> int:\n    """Doc."""\n    return x\n'
        report = auditDocstringCoverage({"pkg/mod.py": source})
        self.assertTrue(report["ok"])
        self.assertEqual(report["parse_errors"], [])

    def test_empty_text_file_is_an_empty_module(self) -> None:
        report = auditDocstringCoverage({"pkg/mod.py": "", "pkg/other.py": "   \n"})
        self.assertEqual(len(report["modules"]), 2)
        self.assertTrue(report["ok"])


class TestClassesAndMethods(unittest.TestCase):
    """Method qualification, nested classes and excused dunder overrides."""

    def test_methods_are_qualified_by_class(self) -> None:
        source = (
            "class Parser:\n"
            "    def parse(self, text: str) -> list[str]:\n"
            "        return text.split()\n\n"
            "    def render(self: 'Parser', items: list[str]) -> str:\n"
            '        """Join items."""\n'
            "        return ' '.join(items)\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["public_functions"], 2)
        self.assertEqual(entry["missing_docstrings"], ["Parser.parse"])
        self.assertEqual(entry["missing_annotations"], ["Parser.parse"])
        self.assertEqual(entry["hardening_score"], 50.0)
        self.assertEqual(entry["hardening_priority"], "high")

    def test_nested_classes_get_dotted_qualnames(self) -> None:
        source = (
            "class Outer:\n"
            "    class Inner:\n"
            "        def run(self: 'Outer.Inner', x: int) -> int:\n"
            "            return x\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["missing_docstrings"], ["Outer.Inner.run"])
        self.assertEqual(entry["missing_annotations"], [])
        self.assertEqual(entry["hardening_score"], 60.0)

    def test_classes_defined_inside_functions_are_not_entered(self) -> None:
        source = (
            "def outer() -> None:\n"
            '    """Outer."""\n'
            "    class Inner:\n"
            "        def run(self, x):\n"
            '            """Run."""\n'
            "            return x\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["public_functions"], 1)
        self.assertEqual(entry["missing_docstrings"], [])
        self.assertEqual(entry["missing_annotations"], [])

    def test_local_function_inside_a_function_is_never_counted(self) -> None:
        source = (
            "def outer() -> None:\n"
            '    """Outer."""\n'
            "    def inner(x):\n"
            "        pass\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["public_functions"], 1)
        self.assertEqual(entry["hardening_score"], 0.0)

    def test_private_methods_are_not_counted(self) -> None:
        source = (
            "class Parser:\n"
            "    def _tokenize(self: 'Parser', text: str) -> list[str]:\n"
            "        return text.split()\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["public_functions"], 0)

    def test_dunder_overrides_of_a_public_class_are_excused(self) -> None:
        source = (
            "class Point:\n"
            "    def __init__(self, x: int, y: int) -> None:\n"
            "        self.x = x\n"
            "        self.y = y\n\n"
            "    def __repr__(self):\n"
            "        return f'Point({self.x}, {self.y})'\n\n"
            "    def __eq__(self, other: object) -> bool:\n"
            "        return isinstance(other, Point)\n"
        )
        report = auditDocstringCoverage({"model.py": source})
        entry = report["modules"][0]
        self.assertEqual(entry["public_functions"], 3)
        self.assertEqual(entry["documented_functions"], 0)
        self.assertEqual(entry["annotated_functions"], 0)
        self.assertEqual(
            entry["missing_docstrings"],
            ["Point.__init__", "Point.__repr__", "Point.__eq__"],
        )
        self.assertEqual(
            entry["missing_annotations"],
            ["Point.__init__", "Point.__repr__", "Point.__eq__"],
        )
        self.assertEqual(entry["docstring_coverage"], 0.0)
        self.assertEqual(entry["annotation_coverage"], 0.0)
        self.assertEqual(entry["combined_coverage"], 0.0)
        self.assertEqual(entry["hardening_score"], 0.0)
        self.assertEqual(entry["hardening_priority"], "none")
        self.assertTrue(report["ok"])

    def test_dunder_overrides_of_a_private_class_are_not_counted(self) -> None:
        source = "class _Internal:\n    def __init__(self, x):\n        self.x = x\n"
        entry = audit_one(source)
        self.assertEqual(entry["public_functions"], 0)
        self.assertEqual(entry["hardening_score"], 0.0)

    def test_module_level_dunder_function_is_private(self) -> None:
        for name in ("__getattr__", "__weird"):
            with self.subTest(name=name):
                entry = audit_one(f"def {name}(x):\n    pass\n")
                self.assertEqual(entry["public_functions"], 0)
        entry = audit_one("def __all_names__(x):\n    pass\n")
        self.assertEqual(entry["public_functions"], 0)

    def test_unusual_dunder_overrides_are_private(self) -> None:
        source = "class Weird:\n    def __custom__(self, x):\n        return x\n"
        entry = audit_one(source)
        self.assertEqual(entry["public_functions"], 0)
        self.assertEqual(entry["hardening_score"], 0.0)

    def test_implementation_hooks_are_excused(self) -> None:
        source = (
            "class Registry:\n"
            "    def __set_name__(self, owner, name):\n"
            "        self.name = name\n"
        )
        report = auditDocstringCoverage({"registry.py": source})
        self.assertTrue(report["ok"])
        self.assertEqual(report["modules"][0]["public_functions"], 1)
        self.assertEqual(report["modules"][0]["hardening_score"], 0.0)

    def test_public_class_with_uncovered_dunder_still_ok(self) -> None:
        report = auditDocstringCoverage(
            {"registry.py": "class Holder:\n    def __init__(self):\n        self.x = 1\n"}
        )
        self.assertTrue(report["ok"])
        self.assertEqual(report["modules"][0]["missing_docstrings"], ["Holder.__init__"])

    def test_exemption_is_scoped_to_public_classes(self) -> None:
        source = (
            "class _Hidden:\n"
            "    def __repr__(self):\n"
            "        return '_Hidden'\n\n"
            "class Shown:\n"
            "    def __repr__(self):\n"
            "        return 'Shown'\n"
        )
        entry = audit_one(source)
        self.assertEqual(entry["public_functions"], 1)
        self.assertEqual(entry["missing_docstrings"], ["Shown.__repr__"])
        self.assertEqual(entry["hardening_score"], 0.0)
        self.assertEqual(entry["hardening_priority"], "none")

    def test_no_argument_dunder_override_is_excused(self) -> None:
        source = "class Marker:\n    def __enter__(self):\n        return self\n"
        report = auditDocstringCoverage({"marker.py": source})
        self.assertTrue(report["ok"])
        self.assertEqual(report["modules"][0]["public_functions"], 1)
        self.assertEqual(report["modules"][0]["missing_docstrings"], ["Marker.__enter__"])

    def test_dunder_with_parameters_is_counted_only_when_protocol(self) -> None:
        protocol = audit_one(
            "class Row:\n    def __call__(self, other):\n        return other\n"
        )
        self.assertEqual(protocol["public_functions"], 1)
        self.assertEqual(protocol["missing_docstrings"], ["Row.__call__"])
        self.assertEqual(protocol["hardening_score"], 0.0)

        other = audit_one(
            "class Row:\n    def __render__(self, other):\n        return other\n"
        )
        self.assertEqual(other["public_functions"], 0)
        self.assertEqual(other["hardening_score"], 0.0)

    def test_unusual_no_argument_dunder_is_excused(self) -> None:
        source = "class Holder:\n    def __freeze__(self):\n        return None\n"
        report = auditDocstringCoverage({"holder.py": source})
        self.assertTrue(report["ok"])
        self.assertEqual(report["modules"][0]["public_functions"], 1)
        self.assertEqual(report["modules"][0]["missing_docstrings"], ["Holder.__freeze__"])


class TestParseErrors(unittest.TestCase):
    """Unparseable and undecodable files are reported by path only."""

    def test_syntax_error_is_listed_and_not_ranked(self) -> None:
        report = auditDocstringCoverage(
            {
                "pkg/bad.py": "def broken(:\n    pass\n",
                "pkg/good.py": 'def f(x: int) -> int:\n    """Doc."""\n    return x\n',
            }
        )
        self.assertEqual(report["parse_errors"], ["pkg/bad.py"])
        self.assertEqual([m["path"] for m in report["modules"]], ["pkg/good.py"])
        self.assertFalse(report["ok"])

    def test_parse_errors_are_sorted_and_normalized(self) -> None:
        report = auditDocstringCoverage(
            {
                "b.py": "def b(:\n",
                "a.py": "await x\n",
                ".\\c.py": "nonlocal x\n",
            }
        )
        self.assertEqual(report["parse_errors"], ["a.py", "b.py", "c.py"])
        self.assertEqual(report["modules"], [])

    def test_compile_stage_errors_are_parse_errors(self) -> None:
        for source in ("await x\n", "return 1\n", "yield 1\n", "nonlocal x\n", "break\n"):
            with self.subTest(source=source):
                report = auditDocstringCoverage({"m.py": source})
                self.assertEqual(report["parse_errors"], ["m.py"])
                self.assertEqual(report["modules"], [])

    def test_invalid_utf8_bytes_is_a_parse_error(self) -> None:
        report = auditDocstringCoverage({"pkg/mod.py": b"\xff\xfe\x00"})
        self.assertEqual(report["parse_errors"], ["pkg/mod.py"])
        self.assertFalse(report["ok"])

    def test_parse_error_does_not_leak_source_text(self) -> None:
        secret = "def leaky(:\n    token = 'not-for-output'\n"
        report = auditDocstringCoverage({"pkg/mod.py": secret})
        rendered = json.dumps(report)
        self.assertNotIn("leaky", rendered)
        self.assertNotIn("not-for-output", rendered)

    def test_uninspected_inputs_are_not_parsed(self) -> None:
        report = auditDocstringCoverage(
            {
                "tests/test_bad.py": "def broken(:\n",
                "README.md": "not python at all\n",
                "pkg/stub.pyi": "def broken(:\n",
            }
        )
        self.assertEqual(report["parse_errors"], [])
        self.assertTrue(report["ok"])


class TestInvalidInputs(unittest.TestCase):
    """Wrong types raise ``TypeError``; unusable paths raise ``ValueError``."""

    def test_sources_must_be_a_mapping(self) -> None:
        for bad in (None, 42, ["m.py"], "m.py", b"m.py", iter(["m.py"])):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                auditDocstringCoverage(bad)  # type: ignore[arg-type]

    def test_paths_must_be_strings(self) -> None:
        for bad_key in (1, None, b"m.py"):
            with self.subTest(bad_key=bad_key), self.assertRaises(TypeError):
                auditDocstringCoverage({bad_key: "x = 1\n"})  # type: ignore[dict-item]

    def test_text_must_be_str_or_bytes(self) -> None:
        for bad_text in (None, 1, ["x"], {"x": 1}):
            with self.subTest(bad_text=bad_text), self.assertRaises(TypeError):
                auditDocstringCoverage({"m.py": bad_text})  # type: ignore[dict-item]

    def test_type_errors_do_not_echo_the_value(self) -> None:
        with self.assertRaises(TypeError) as caught:
            auditDocstringCoverage({"m.py": 12345})  # type: ignore[dict-item]
        self.assertNotIn("12345", str(caught.exception))

    def test_bad_paths_raise_value_error(self) -> None:
        for bad_path in ("", "   ", ".", "./", "..", "././", "/"):
            with self.subTest(bad_path=bad_path), self.assertRaises(ValueError):
                auditDocstringCoverage({bad_path: "x = 1\n"})

    def test_duplicate_normalized_paths_raise_value_error(self) -> None:
        pairs = (
            ("src/pkg/mod.py", "./src/pkg/mod.py"),
            ("src\\pkg\\mod.py", "src/pkg/mod.py"),
            ("src//pkg//mod.py", "src/pkg/mod.py"),
        )
        for first, second in pairs:
            with self.subTest(first=first), self.assertRaises(ValueError):
                auditDocstringCoverage({first: "x = 1\n", second: "y = 2\n"})

    def test_duplicate_check_covers_ignored_files(self) -> None:
        with self.assertRaises(ValueError):
            auditDocstringCoverage(
                {"README.md": "a", "./README.md": "b"}
            )

    def test_duplicate_error_does_not_echo_the_path(self) -> None:
        with self.assertRaises(ValueError) as caught:
            auditDocstringCoverage({"pkg/mod.py": "x = 1\n", "./pkg/mod.py": "x = 1\n"})
        self.assertNotIn("pkg/mod.py", str(caught.exception))

    def test_parent_segments_are_rejected(self) -> None:
        for bad_path in ("pkg/../mod.py", "..\\mod.py", "a/b/../../c.py"):
            with self.subTest(bad_path=bad_path), self.assertRaises(ValueError):
                auditDocstringCoverage({bad_path: "x = 1\n"})

    def test_ignored_files_are_still_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            auditDocstringCoverage({"README.md": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            auditDocstringCoverage({1: "x"})  # type: ignore[dict-item]


class TestDeterminism(unittest.TestCase):
    """The same inputs always yield the same report."""

    def test_repeated_calls_are_equal(self) -> None:
        sources = {
            "pkg/a.py": "def f(x):\n    pass\n",
            "pkg/b.py": 'def g(x: int) -> int:\n    """Doc."""\n    return x\n',
            "pkg/c.py": "def h(:\n",
        }
        first = auditDocstringCoverage(sources)
        second = auditDocstringCoverage(sources)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first), json.dumps(second))

    def test_result_is_independent_of_input_order(self) -> None:
        sources = {
            "pkg/zeta.py": "def f(x):\n    pass\n",
            "pkg/alpha.py": 'def g(x: int) -> int:\n    return x\n',
            "pkg/mid.py": 'def h(x: int) -> int:\n    """Doc."""\n    return x\n',
            "pkg/broken.py": "def bad(:\n",
        }
        shuffled = list(sources.items())
        shuffled.reverse()
        self.assertEqual(
            auditDocstringCoverage(sources), auditDocstringCoverage(dict(shuffled))
        )

    def test_input_mapping_is_not_mutated(self) -> None:
        sources = {"pkg/a.py": "def f(x):\n    pass\n"}
        snapshot = dict(sources)
        auditDocstringCoverage(sources)
        self.assertEqual(sources, snapshot)

    def test_mapping_values_with_custom_mapping_type(self) -> None:
        from types import MappingProxyType

        report = auditDocstringCoverage(
            MappingProxyType({"pkg/a.py": "def f(x):\n    pass\n"})
        )
        self.assertEqual(report["modules"][0]["path"], "pkg/a.py")


class TestTerminology(unittest.TestCase):
    """Approved wording only; no personal, model or provider names."""

    def test_module_docstring_uses_approved_terms(self) -> None:
        import repo_ready.ast_docstring_coverage_audit as module

        text = module.__doc__ or ""
        self.assertIn("public repo", text)
        self.assertIn("private repo", text)
        self.assertIn("Graded", text)
        self.assertIn("The Ormas team", text)

    def test_public_docstrings_avoid_banned_terms(self) -> None:
        import repo_ready.ast_docstring_coverage_audit as module

        documents = [module.__doc__ or ""]
        for name in module.__all__:
            obj = getattr(module, name)
            doc = getattr(obj, "__doc__", None)
            if isinstance(doc, str):
                documents.append(doc)
            if hasattr(obj, "__dataclass_fields__"):
                for field in obj.__dataclass_fields__.values():
                    if isinstance(field.type, str):
                        documents.append(field.type)
        for text in documents:
            lowered = text.lower()
            for marker in ("api_key", "password", "secret", "personal name"):
                self.assertNotIn(marker, lowered)
            self.assertNotIn("chat", lowered)
            self.assertNotIn("provider", lowered)

    def test_source_uses_approved_terms(self) -> None:
        from pathlib import Path

        import repo_ready.ast_docstring_coverage_audit as module

        source = Path(module.__file__).read_text(encoding="utf-8")
        self.assertIn("public repo", source)
        self.assertIn("private repo", source)
        self.assertIn("Graded", source)

    def test_fixture_vocabulary(self) -> None:
        source = (
            "# This module serves the public repo and private repo alike;\n"
            "# the Graded check runs offline.  Maintained by The Ormas team.\n"
            'def describe(visibility: str) -> str:\n'
            '    """Return the wording used in reports."""\n'
            "    return visibility\n"
        )
        report = auditDocstringCoverage({"pkg/report.py": source})
        self.assertTrue(report["ok"])


if __name__ == "__main__":
    unittest.main()
