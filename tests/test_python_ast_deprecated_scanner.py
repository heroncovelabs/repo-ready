import dataclasses
import textwrap
import unittest

from repo_ready.python_ast_deprecated_scanner import (
    AstDeprecationHit,
    scan_python_deprecations,
)


def scan(source: str, path: str = "mod.py") -> list[AstDeprecationHit]:
    return scan_python_deprecations({path: textwrap.dedent(source)})


def spans(hits: list[AstDeprecationHit]) -> list[tuple]:
    return [
        (h.rule_id, h.symbol, h.line, h.column, h.end_line, h.end_column)
        for h in hits
    ]


class TestModuleImports(unittest.TestCase):
    def test_each_deprecated_module_is_reported_with_replacement(self) -> None:
        cases = {
            "distutils": ("distutils-import", "setuptools"),
            "imp": ("imp-import", "importlib"),
            "cgi": ("cgi-import", "email.message"),
            "cgitb": ("cgitb-import", "traceback"),
            "asyncore": ("asyncore-import", "asyncio"),
            "asynchat": ("asynchat-import", "asyncio"),
            "pkg_resources": ("pkg_resources-import", "importlib.metadata"),
        }
        for module, (rule_id, replacement) in cases.items():
            with self.subTest(module=module):
                hits = scan(f"import {module}\n")
                self.assertEqual(len(hits), 1)
                hit = hits[0]
                self.assertEqual(hit.rule_id, rule_id)
                self.assertEqual(hit.symbol, module)
                self.assertIn(replacement, hit.replacement)
                self.assertIn(module, hit.message)
                self.assertEqual(
                    (hit.line, hit.column, hit.end_line, hit.end_column),
                    (1, 8, 1, 8 + len(module)),
                )

    def test_import_alias_span_covers_alias_only(self) -> None:
        hits = scan("import os, imp as legacy, sys\n")
        self.assertEqual(spans(hits), [("imp-import", "imp", 1, 12, 1, 25)])

    def test_submodule_import_is_reported(self) -> None:
        hits = scan("import distutils.core\n")
        self.assertEqual(
            spans(hits),
            [("distutils-import", "distutils.core", 1, 8, 1, 22)],
        )

    def test_from_import_spans_whole_statement(self) -> None:
        hits = scan(
            """\
            from distutils.core import (
                setup,
            )
            """
        )
        self.assertEqual(
            spans(hits),
            [("distutils-import", "distutils.core", 1, 1, 3, 2)],
        )

    def test_nested_import_in_function_has_indented_column(self) -> None:
        hits = scan(
            """\
            def load():
                import pkg_resources
            """
        )
        self.assertEqual(
            spans(hits),
            [("pkg_resources-import", "pkg_resources", 2, 12, 2, 25)],
        )

    def test_relative_imports_are_ignored(self) -> None:
        self.assertEqual(scan("from . import imp\nfrom .cgi import x\n"), [])

    def test_similarly_named_modules_are_ignored(self) -> None:
        source = """\
            import importlib
            import impish
            import cgitbx
            from asyncio import imp
            import distutils_extra
            """
        self.assertEqual(scan(source), [])


class TestDeprecatedCalls(unittest.TestCase):
    def test_datetime_module_utcnow(self) -> None:
        hits = scan("import datetime\nnow = datetime.datetime.utcnow()\n")
        self.assertEqual(
            spans(hits),
            [("datetime-utcnow", "datetime.datetime.utcnow", 2, 7, 2, 33)],
        )
        self.assertEqual(
            hits[0].replacement, "datetime.datetime.now(datetime.UTC)"
        )

    def test_from_import_with_alias(self) -> None:
        hits = scan("from datetime import datetime as dt\nx = dt.utcnow()\n")
        self.assertEqual(
            spans(hits),
            [("datetime-utcnow", "datetime.datetime.utcnow", 2, 5, 2, 16)],
        )

    def test_module_alias(self) -> None:
        hits = scan("import datetime as d\nd.datetime.utcnow()\n")
        self.assertEqual([h.rule_id for h in hits], ["datetime-utcnow"])

    def test_unittest_make_suite(self) -> None:
        hits = scan(
            """\
            import unittest
            from unittest import makeSuite as ms

            a = unittest.makeSuite(Case)
            b = ms(Case)
            """
        )
        self.assertEqual(
            spans(hits),
            [
                ("unittest-makesuite", "unittest.makeSuite", 4, 5, 4, 29),
                ("unittest-makesuite", "unittest.makeSuite", 5, 5, 5, 13),
            ],
        )
        self.assertIn("loadTestsFromTestCase", hits[0].replacement)

    def test_multiline_call_span(self) -> None:
        hits = scan(
            """\
            import datetime
            value = datetime.datetime.utcnow(
            )
            """
        )
        self.assertEqual(
            spans(hits),
            [("datetime-utcnow", "datetime.datetime.utcnow", 2, 9, 3, 2)],
        )

    def test_unimported_names_do_not_match(self) -> None:
        source = """\
            now = datetime.datetime.utcnow()
            suite = unittest.makeSuite(Case)
            """
        self.assertEqual(scan(source), [])

    def test_non_deprecated_calls_and_references_are_ignored(self) -> None:
        source = """\
            import datetime
            import unittest
            datetime.datetime.now(datetime.UTC)
            ref = datetime.datetime.utcnow
            unittest.TestLoader().loadTestsFromTestCase(Case)
            obj.utcnow()
            """
        self.assertEqual(scan(source), [])

    def test_columns_count_characters_not_bytes(self) -> None:
        hits = scan('import datetime\ns = "é"; datetime.datetime.utcnow()\n')
        self.assertEqual(
            spans(hits),
            [("datetime-utcnow", "datetime.datetime.utcnow", 2, 10, 2, 36)],
        )


class TestScanBehaviour(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(scan_python_deprecations({}), [])
        self.assertEqual(scan_python_deprecations({"a.py": ""}), [])

    def test_results_sorted_by_path_then_position(self) -> None:
        source_map = {
            "b.py": "import imp\n",
            "a.py": "import datetime\ndatetime.datetime.utcnow()\nimport cgi\n",
        }
        hits = scan_python_deprecations(source_map)
        self.assertEqual(
            [(h.path, h.line, h.rule_id) for h in hits],
            [
                ("a.py", 2, "datetime-utcnow"),
                ("a.py", 3, "cgi-import"),
                ("b.py", 1, "imp-import"),
            ],
        )

    def test_deterministic_across_insertion_order(self) -> None:
        first = {"x.py": "import asyncore\n", "y.py": "import asynchat\n"}
        second = dict(reversed(list(first.items())))
        self.assertEqual(
            scan_python_deprecations(first), scan_python_deprecations(second)
        )

    def test_syntax_error_reported_without_aborting(self) -> None:
        hits = scan_python_deprecations(
            {"bad.py": "import imp\ndef broken(:\n", "good.py": "import cgi\n"}
        )
        self.assertEqual(
            [(h.path, h.rule_id) for h in hits],
            [("bad.py", "parse-error"), ("good.py", "cgi-import")],
        )
        self.assertEqual(hits[0].line, 2)
        self.assertIn("could not parse", hits[0].message)

    def test_null_byte_source_reported_as_parse_error(self) -> None:
        hits = scan_python_deprecations({"nul.py": "x = 1\x00\n"})
        self.assertEqual([h.rule_id for h in hits], ["parse-error"])

    def test_crlf_line_endings(self) -> None:
        hits = scan_python_deprecations({"w.py": "import os\r\nimport imp\r\n"})
        self.assertEqual(spans(hits), [("imp-import", "imp", 2, 8, 2, 11)])

    def test_hit_is_frozen_dataclass(self) -> None:
        hit = scan("import imp\n")[0]
        self.assertEqual(
            [f.name for f in dataclasses.fields(hit)],
            [
                "path",
                "line",
                "column",
                "end_line",
                "end_column",
                "rule_id",
                "symbol",
                "message",
                "replacement",
            ],
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            hit.line = 5  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
