"""Tests for the static ``__all__`` audit of package ``__init__.py`` files.

The audit parses every regular package ``__init__.py`` under ``root/src_dir``
without importing or executing it and reports which public module-level names
are omitted from a literal ``__all__`` and which listed names are not bound.
"""

import ast
import json
import os
import tempfile
import textwrap
import unittest
from collections.abc import Mapping
from pathlib import Path

from repo_ready.package_exports_audit import audit_python_all_exports
from repo_ready.symbol_index import build_python_symbol_graph

ENTRY_KEYS = {"path", "has_all", "missing", "undefined"}
TOP_KEYS = {"packages", "parse_errors", "ok"}


def expected_package(path, *, has_all, missing=(), undefined=()):
    return {
        "path": path,
        "has_all": has_all,
        "missing": list(missing),
        "undefined": list(undefined),
    }


def expected_result(*, packages=(), parse_errors=(), ok):
    return {
        "packages": list(packages),
        "parse_errors": list(parse_errors),
        "ok": ok,
    }


class ExportAuditTestCase(unittest.TestCase):
    """Base class providing a temporary repository ``root`` and writers."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()
        self.outside = self.base / "outside"
        self.outside.mkdir()

    def write(self, rel: str, text: str) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    def write_init(self, rel_dir: str, text: str) -> Path:
        rel = f"{rel_dir}/__init__.py" if rel_dir else "__init__.py"
        return self.write(rel, text)

    def audit(self, *args, **kwargs):
        return audit_python_all_exports(self.root, *args, **kwargs)

    def assert_schema(self, result: object) -> None:
        self.assertIsInstance(result, Mapping)
        self.assertEqual(set(result), TOP_KEYS)
        self.assertIsInstance(result["packages"], list)
        self.assertIsInstance(result["parse_errors"], list)
        self.assertIs(type(result["ok"]), bool)
        for entry in result["packages"]:
            self.assertIsInstance(entry, Mapping)
            self.assertEqual(set(entry), ENTRY_KEYS)
            self.assertIsInstance(entry["path"], str)
            self.assertIs(type(entry["has_all"]), bool)
            self.assertIsInstance(entry["missing"], list)
            self.assertIsInstance(entry["undefined"], list)
            for name in entry["missing"] + entry["undefined"]:
                self.assertIsInstance(name, str)
            self.assertEqual(entry["missing"], sorted(set(entry["missing"])))
            self.assertEqual(entry["undefined"], sorted(set(entry["undefined"])))
        for rel in result["parse_errors"]:
            self.assertIsInstance(rel, str)

    def assert_report(self, result: object, *, packages, parse_errors=(), ok) -> None:
        self.assert_schema(result)
        self.assertEqual(result, expected_result(packages=packages, parse_errors=parse_errors, ok=ok))


class TestCompletePackage(ExportAuditTestCase):
    def test_full_literal_all_is_clean(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            from collections import OrderedDict
            import json
            import os.path as osp
            from os import path

            __version__ = "1.2.3"
            LIMIT = 3

            def helper():
                return LIMIT

            async def fetch():
                return None

            class Engine:
                def run(self):
                    return helper()

            __all__ = [
                "Engine",
                "LIMIT",
                "OrderedDict",
                "__version__",
                "fetch",
                "helper",
                "json",
                "osp",
                "path",
            ]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )

    def test_nested_packages_are_all_clean(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            from .core import Engine
            __all__ = ["Engine"]
            """,
        )
        self.write("src/pkg/core.py", "class Engine:\n    pass\n")
        self.write_init(
            "src/pkg/sub",
            """\
            async def go():
                return 1
            __all__ = ("go",)
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True),
                expected_package("src/pkg/sub/__init__.py", has_all=True),
            ],
            ok=True,
        )


class TestMissingNames(ExportAuditTestCase):
    def test_omitted_public_bindings_are_sorted_and_deduplicated(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            import os
            import sys as system
            from collections import OrderedDict
            from typing import TYPE_CHECKING

            ALPHA = 1
            zeta = 2
            alpha = 3

            def beta():
                pass

            def beta():
                pass

            async def gamma():
                pass

            class Delta:
                pass

            __all__ = ["Delta", "system"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package(
                    "src/pkg/__init__.py",
                    has_all=True,
                    missing=[
                        "ALPHA",
                        "OrderedDict",
                        "TYPE_CHECKING",
                        "alpha",
                        "beta",
                        "gamma",
                        "os",
                        "zeta",
                    ],
                )
            ],
            ok=False,
        )

    def test_private_bindings_are_not_required(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            import _private_mod
            from os import _exit as _leave

            _cache = {}
            __hidden = 1

            def _helper():
                pass

            class _Impl:
                pass

            def public():
                pass

            __all__ = ["_Impl", "public"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )

        self.write_init(
            "src/pkg/sub",
            """\
            _cache = {}

            def _helper():
                pass

            def public():
                pass

            __all__ = ["public"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True),
                expected_package("src/pkg/sub/__init__.py", has_all=True),
            ],
            ok=True,
        )

    def test_version_need_not_be_listed(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            __version__ = "0.1.0"

            __all__ = []
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )

        self.write_init(
            "src/pkg/sub",
            """\
            __version__ = "0.1.0"
            VERSION_INFO = (0, 1)

            __all__ = ["VERSION_INFO"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True),
                expected_package("src/pkg/sub/__init__.py", has_all=True),
            ],
            ok=True,
        )


class TestProblematicExportLists(ExportAuditTestCase):
    def test_missing_all_fails_even_without_public_names(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            from .core import _impl
            __version__ = "1.0"
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=False)],
            ok=False,
        )

    def test_missing_all_reports_public_names(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            import os

            def run():
                pass
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=False, missing=["os", "run"])
            ],
            ok=False,
        )

    def test_empty_all_exports_nothing(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            def run():
                pass

            __all__ = []
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True, missing=["run"])
            ],
            ok=False,
        )

    def test_undefined_names_are_reported(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            def run():
                pass

            __all__ = ["gone", "run"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True, undefined=["gone"])
            ],
            ok=False,
        )

    def test_listed_private_name_must_be_bound(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            _real = 1

            __all__ = ["_ghost", "_real"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True, undefined=["_ghost"])
            ],
            ok=False,
        )

    def test_duplicate_listed_entries_are_deduplicated(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            __all__ = ["a", "a", "ghost", "ghost", "b", "a"]

            a = 1
            b = 2
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True, undefined=["ghost"])
            ],
            ok=False,
        )

    def test_duplicate_unbound_entries_reported_once(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            __all__ = ["z", "z"]

            z = 1
            """,
        )
        self.write_init(
            "src/pkg/sub",
            """\
            __all__ = ["x", "x", "x"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True),
                expected_package("src/pkg/sub/__init__.py", has_all=True, undefined=["x"]),
            ],
            ok=False,
        )


class TestAllListForms(ExportAuditTestCase):
    def test_tuple_all(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            def run():
                pass

            __all__ = ("run",)
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )
        self.write("src/pkg/other.py", "")
        self.write_init(
            "src/pkg/other/../kern",
            """\
            def run():
                pass

            __all__ = ("nope", "run")
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True),
                expected_package("src/pkg/kern/__init__.py", has_all=True, undefined=["nope"]),
            ],
            ok=False,
        )

    def test_annotated_all_assignment(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            from __future__ import annotations

            def run():
                pass

            def helper():
                pass

            __all__: list[
                str
            ] = ["run"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True, missing=["helper"])
            ],
            ok=False,
        )

    def test_augmented_extend_accumulates(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            def run():
                pass

            def stop():
                pass

            __all__ = ["run"]
            __all__ += ["stop"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )

    def test_reassignment_replaces_earlier_entries(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            def run():
                pass

            def stop():
                pass

            __all__ = ["run", "stop"]
            __all__ = ["run"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True, missing=["stop"])
            ],
            ok=False,
        )

    def test_conditional_reassignment_within_list_literal(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            import sys

            def run():
                pass

            def stop():
                pass

            __all__ = ["run", "stop", "sys"]
            if sys.version_info >= (3, 0):
                __all__ = ["run", "stop"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True, missing=["sys"])
            ],
            ok=False,
        )


class TestBindingForms(ExportAuditTestCase):
    def test_assignment_target_forms_bind_names(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            LEFT, RIGHT = 1, 2
            [FIRST, SECOND] = [1, 2]
            (THIRD, *REST) = (1, 2, 3)
            CHAINED = ALSO = 5
            VALUE: int = 7
            NOVALUE: int
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package(
                    "src/pkg/__init__.py",
                    has_all=False,
                    missing=["ALSO", "CHAINED", "FIRST", "LEFT", "REST", "RIGHT", "SECOND", "THIRD", "VALUE"],
                )
            ],
            ok=False,
        )

    def test_valueless_annotation_does_not_bind(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            DECLARED: int
            VALUE: int = 1

            __all__ = ["VALUE"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )

        self.write_init(
            "src/pkg/other",
            """\
            DECLARED: int

            __all__ = ["DECLARED"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True),
                expected_package(
                    "src/pkg/other/__init__.py", has_all=True, undefined=["DECLARED"]
                ),
            ],
            ok=False,
        )

    def test_module_level_compound_statements_bind(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            import sys

            if sys.platform:
                FROM_IF = 1
            else:
                FROM_ELSE = 2

            try:
                import json
            except ImportError:
                FROM_EXCEPT = None
            finally:
                FROM_FINALLY = 3

            for (
                LOOP_NAME
            ) in range(
                2
            ):
                pass

            __all__ = [
                "FROM_ELSE",
                "FROM_EXCEPT",
                "FROM_FINALLY",
                "FROM_IF",
                "LOOP_NAME",
                "json",
                "sys",
            ]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )

    def test_with_statement_binds_alias_and_body_names(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            with open(__file__) as (HANDLE):
                IN_WITH = 4

            __all__ = ["HANDLE", "IN_WITH"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )

    def test_conditional_binding_defined_only_in_else_is_public(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            import sys

            if sys.version_info >= (3, 0):
                pass
            else:
                FALLBACK = 1

            __all__ = []
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True, missing=["FALLBACK", "sys"])
            ],
            ok=False,
        )

    def test_nested_bindings_are_not_module_attributes(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            def factory():
                LOCAL = 1
                import json
                from os import path
                return LOCAL

            async def afactory():
                A_LOCAL = 2

            class Holder:
                ATTR = 3
                import collections

                def method(self):
                    M_LOCAL = 4

            __all__ = ["Holder", "afactory", "factory"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )

        self.write_init(
            "src/pkg/other",
            """\
            def factory():
                LOCAL = 1
                import json

            __all__ = ["LOCAL", "factory", "json"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True),
                expected_package(
                    "src/pkg/other/__init__.py",
                    has_all=True,
                    undefined=["LOCAL", "json"],
                ),
            ],
            ok=False,
        )

    def test_future_import_does_not_create_public_annotations(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            from __future__ import annotations

            def run() -> list[str]:
                return []

            __all__ = ["run"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )

    def test_dotted_and_aliased_imports(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            import os.path
            import xml.etree.ElementTree as ET
            from collections import OrderedDict as OD
            from . import sub
            from .mod import thing
            from . import _private

            __all__ = ["ET", "OD", "os", "sub", "thing"]
            """,
        )
        self.write_init("src/pkg/sub", "")
        self.write("src/pkg/mod.py", "thing = 1\n")
        self.write("src/pkg/_private.py", "")
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True),
                expected_package("src/pkg/sub/__init__.py", has_all=False),
            ],
            ok=False,
        )

    def test_dotted_import_binds_root_name(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            import os.path

            __all__ = ["os", "os.path"]
            """,
        )
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/pkg/__init__.py", has_all=True, undefined=["os.path"])
            ],
            ok=False,
        )

    def test_star_import_does_not_crash(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            from os import *
            from .mod import *

            import os

            __all__ = ["os"]
            """,
        )
        self.write("src/pkg/mod.py", "x = 1\n")
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )

    def test_star_import_alone_yields_missing_all(self) -> None:
        self.write_init("src/pkg", "from os.path import *\n")
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=False)],
            ok=False,
        )


class TestTreeShape(ExportAuditTestCase):
    def test_nested_packages_sorted_by_path(self) -> None:
        self.write_init("src/zeta", "__all__ = []\n")
        self.write_init("src/alpha", "__all__ = []\n")
        self.write_init("src/alpha/beta", "__all__ = []\n")
        self.write_init("src/alpha/beta/gamma", "__all__ = []\n")
        self.write_init("src/a_top", "__all__ = []\n")
        self.write_init("src/alpha_extra", "__all__ = []\n")
        result = self.audit()
        self.assert_report(
            result,
            packages=[
                expected_package("src/a_top/__init__.py", has_all=True),
                expected_package("src/alpha/__init__.py", has_all=True),
                expected_package("src/alpha/beta/__init__.py", has_all=True),
                expected_package("src/alpha/beta/gamma/__init__.py", has_all=True),
                expected_package("src/alpha_extra/__init__.py", has_all=True),
                expected_package("src/zeta/__init__.py", has_all=True),
            ],
            ok=True,
        )

    def test_non_package_files_and_directories_are_ignored(self) -> None:
        self.write("src/module.py", "def run():\n    pass\n")
        self.write("src/ns/pkg/mod.py", "def run():\n    pass\n")
        self.write("src/README.md", "# not python\n")
        self.write_init("src/pkg", "__all__ = []\n")
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )

    def test_empty_source_tree(self) -> None:
        (self.root / "src").mkdir()
        result = self.audit()
        self.assert_report(result, packages=[], ok=True)

    def test_empty_init_file_without_all_fails(self) -> None:
        self.write_init("src/pkg", "")
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=False)],
            ok=False,
        )


class TestSrcDir(ExportAuditTestCase):
    def test_custom_src_dir(self) -> None:
        self.write_init("lib/pkg", "__all__ = []\n")
        self.write_init("src/ignored", """\
            def run():
                pass
            """)
        result = self.audit(src_dir="lib")
        self.assert_report(
            result,
            packages=[expected_package("lib/pkg/__init__.py", has_all=True)],
            ok=True,
        )

    def test_root_relative_paths_keep_src_dir_prefix(self) -> None:
        for src_dir in ("lib", "packages/src"):
            with self.subTest(src_dir=src_dir):
                self.setUp()
                self.write_init(f"{src_dir}/pkg", "__all__ = []\n")
                result = self.audit(src_dir=src_dir)
                self.assert_report(
                    result,
                    packages=[expected_package(f"{src_dir}/pkg/__init__.py", has_all=True)],
                    ok=True,
                )

    def test_dot_src_dir_audits_root(self) -> None:
        self.write_init("pkg", "__all__ = []\n")
        self.write_init("src/other", "__all__ = []\n")
        result = self.audit(src_dir=".")
        self.assert_report(
            result,
            packages=[
                expected_package("pkg/__init__.py", has_all=True),
                expected_package("src/other/__init__.py", has_all=True),
            ],
            ok=True,
        )

    def test_backslash_src_dir_is_accepted(self) -> None:
        self.write_init("lib/pkg", "__all__ = []\n")
        result = self.audit(src_dir="lib\\pkg")
        self.assert_report(
            result,
            packages=[expected_package("lib/pkg/__init__.py", has_all=True)],
            ok=True,
        )

    def test_src_dir_is_keyword_only(self) -> None:
        self.write_init("src/pkg", "__all__ = []\n")
        with self.assertRaises(TypeError):
            audit_python_all_exports(self.root, "src")


class TestRejectedInputs(ExportAuditTestCase):
    def test_missing_root_raises(self) -> None:
        (self.root / "src").mkdir()
        with self.assertRaises(NotADirectoryError):
            audit_python_all_exports(self.root / "absent")

    def test_file_root_raises(self) -> None:
        (self.root / "src").mkdir()
        file_root = self.root / "file.txt"
        file_root.write_text("", encoding="utf-8")
        with self.assertRaises(NotADirectoryError):
            audit_python_all_exports(file_root)

    def test_missing_src_dir_raises(self) -> None:
        self.write("README.md", "# empty repo\n")
        with self.assertRaises(NotADirectoryError):
            self.audit()

    def test_src_dir_pointing_at_file_raises(self) -> None:
        self.write("src", "not a directory\n")
        with self.assertRaises(NotADirectoryError):
            self.audit()

    def test_absolute_src_dir_raises(self) -> None:
        self.write_init("src/pkg", "__all__ = []\n")
        for absolute in (
            self.root / "src",
            str(self.root / "src"),
            Path(os.sep),
        ):
            with self.subTest(src_dir=str(absolute)):
                with self.assertRaises(ValueError):
                    self.audit(src_dir=absolute)

    def test_parent_escaping_src_dir_raises(self) -> None:
        self.write_init("src/pkg", "__all__ = []\n")
        for escaping in ("..", "../src", "src/../..", "src\\..\\..", "a/../../b"):
            with self.subTest(src_dir=escaping):
                with self.assertRaises(ValueError):
                    self.audit(src_dir=escaping)

    def test_parent_spelling_that_stays_inside_is_allowed(self) -> None:
        self.write_init("lib/pkg", "__all__ = []\n")
        result = self.audit(src_dir="src/../lib")
        self.assert_report(
            result,
            packages=[expected_package("lib/pkg/__init__.py", has_all=True)],
            ok=True,
        )


class TestUnparsableSources(ExportAuditTestCase):
    def test_syntax_error_reports_path_only(self) -> None:
        self.write("src/bad/__init__.py", "API_KEY = 'sk-secret'\ndef broken(:\n")
        result = self.audit()
        self.assert_report(
            result,
            packages=[],
            parse_errors=["src/bad/__init__.py"],
            ok=False,
        )
        rendered = repr(result)
        self.assertNotIn("sk-secret", rendered)
        self.assertNotIn("broken", rendered)
        self.assertNotIn("SyntaxError", rendered)

    def test_syntax_error_mixed_with_valid_packages(self) -> None:
        self.write_init("src/good", "__all__ = []\n")
        self.write_init("src/broken", "def oops(:\n")
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/good/__init__.py", has_all=True)],
            parse_errors=["src/broken/__init__.py"],
            ok=False,
        )


class TestSkippedEntries(ExportAuditTestCase):
    def test_hidden_cache_and_vendor_dirs_are_skipped(self) -> None:
        self.write_init("src/pkg", "__all__ = []\n")
        for rel in (
            ".git/hooks/__init__.py",
            ".venv/lib/__init__.py",
            "node_modules/dep/__init__.py",
            "vendor/dep/__init__.py",
            "src/.hidden/__init__.py",
            "src/.mypy_cache/__init__.py",
            "src/pkg/__pycache__/__init__.py",
            "src/pkg/.venv/__init__.py",
        ):
            self.write(rel, "def run():\n    pass\n")
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )

    def test_symlinked_init_is_skipped(self) -> None:
        target = self.outside / "init.py"
        target.write_text("def leaked():\n    pass\n", encoding="utf-8")
        self.write_init("src/pkg", "__all__ = []\n")
        link = self.root / "src" / "linked" / "__init__.py"
        link.parent.mkdir(parents=True)
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError) as exc:  # pragma: no cover
            self.skipTest(f"symlinks unavailable: {exc}")
        if not link.is_symlink():  # pragma: no cover
            self.skipTest("platform did not create a symlink")
        result = self.audit()
        self.assert_report(
            result,
            packages=[expected_package("src/pkg/__init__.py", has_all=True)],
            ok=True,
        )


class TestDeterminism(ExportAuditTestCase):
    def populate(self) -> None:
        self.write_init(
            "src/pkg",
            """\
            from .core import Engine, _hidden
            import os

            def run():
                pass

            __all__ = ["Engine", "run"]
            """,
        )
        self.write("src/pkg/core.py", "class Engine:\n    pass\n")
        self.write_init("src/pkg/sub", "__all__ = ['gone']\n")
        self.write_init("src/aaa", "__all__ = []\n")

    def test_path_and_str_roots_agree(self) -> None:
        self.populate()
        by_path = audit_python_all_exports(self.root)
        by_str = audit_python_all_exports(str(self.root))
        self.assertEqual(by_path, by_str)
        self.assert_report(
            by_path,
            packages=[
                expected_package("src/aaa/__init__.py", has_all=True),
                expected_package("src/pkg/__init__.py", has_all=True, missing=["os"]),
                expected_package("src/pkg/sub/__init__.py", has_all=True, undefined=["gone"]),
            ],
            ok=False,
        )

    def test_repeated_calls_match_and_round_trip(self) -> None:
        self.populate()
        first = self.audit()
        second = self.audit()
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assert_schema(json.loads(json.dumps(first)))

    def test_reverse_creation_order_matches(self) -> None:
        self.write_init("src/zeta", "__all__ = ['nope']\n")
        self.write_init("src/alpha", "__all__ = []\n")
        forward = self.audit()
        self.setUp()
        self.write_init("src/alpha", "__all__ = []\n")
        self.write_init("src/zeta", "__all__ = ['nope']\n")
        backward = self.audit()
        self.assertEqual(forward, backward)
        self.assertEqual(json.loads(json.dumps(backward)), forward)


class TestRepositorySourceTree(ExportAuditTestCase):
    """Cross-check the real ``src`` tree against the symbol-index walker.

    The expectations come from the repository files and the independent
    ``build_python_symbol_graph`` walker, so the ``repo_ready`` package still
    audits clean once this module is added.
    """

    def test_live_src_tree_matches_symbol_graph(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        self.assertTrue((repo_root / "src").is_dir())
        graph = build_python_symbol_graph(repo_root)
        result = audit_python_all_exports(repo_root, src_dir="src")
        self.assert_schema(result)
        self.assertEqual(result["parse_errors"], [])
        expected_paths = sorted(
            rel
            for rel in graph.modules.values()
            if rel.startswith("src/") and rel.endswith("/__init__.py")
        )
        self.assertEqual([entry["path"] for entry in result["packages"]], expected_paths)
        for entry in result["packages"]:
            with self.subTest(path=entry["path"]):
                tree = ast.parse((repo_root / entry["path"]).read_text(encoding="utf-8"))
                module_names = {
                    node.name
                    for node in tree.body
                    if isinstance(
                        node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    )
                }
                self.assertLessEqual(set(entry["missing"]), module_names)
                assigned = {
                    target.id
                    for node in tree.body
                    if isinstance(node, ast.Assign)
                    for target in node.targets
                    if isinstance(target, ast.Name)
                }
                self.assertLessEqual(set(entry["undefined"]), assigned | module_names)


if __name__ == "__main__":
    unittest.main()
