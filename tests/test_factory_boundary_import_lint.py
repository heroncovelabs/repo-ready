import dataclasses
import itertools
import unittest

from repo_ready.factory_boundary_import_lint import (
    DYNAMIC_IMPORT,
    INVALID_RELATIVE_IMPORT,
    PRIVATE_IMPORT,
    SYNTAX_ERROR,
    BoundaryLintError,
    BoundaryPolicy,
    BoundaryViolation,
    check_files,
    check_source,
    format_report,
    is_within,
    module_name_for_path,
    validate_module_name,
)

POLICY = BoundaryPolicy(
    public_packages=("partner_connectors",),
    private_packages=("factory_server", "partner_core.engine"),
)


def rules(violations: tuple[BoundaryViolation, ...]) -> list[tuple[str, str]]:
    return [(violation.rule, violation.imported) for violation in violations]


class TestModuleNames(unittest.TestCase):
    def test_validate_strips_and_accepts_dotted_names(self) -> None:
        self.assertEqual(validate_module_name("  a.b_c.d1 "), "a.b_c.d1")

    def test_validate_rejects_invalid_names(self) -> None:
        for bad in ("", "   ", ".a", "a.", "a..b", "1a", "a-b", "a b", None, 3):
            with self.subTest(bad=bad), self.assertRaises(BoundaryLintError):
                validate_module_name(bad)  # type: ignore[arg-type]

    def test_is_within_respects_package_boundaries(self) -> None:
        self.assertTrue(is_within("factory_server", "factory_server"))
        self.assertTrue(is_within("factory_server.api", "factory_server"))
        self.assertFalse(is_within("factory_server_extra", "factory_server"))
        self.assertFalse(is_within("factory", "factory_server"))

    def test_module_name_for_path(self) -> None:
        cases = {
            "src/partner_connectors/client.py": "partner_connectors.client",
            "partner_connectors/client.py": "partner_connectors.client",
            "src/partner_connectors/__init__.py": "partner_connectors",
            "./src//partner_connectors\\sub\\x.py": "partner_connectors.sub.x",
            "src.py": "src",
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(module_name_for_path(path), expected)

    def test_module_name_for_path_rejects_invalid_paths(self) -> None:
        for bad in (
            "",
            "/abs/x.py",
            "../x.py",
            "a/../../x.py",
            "a/readme.md",
            "src/__init__.py",
            "a-b/x.py",
            "a/1x.py",
            None,
        ):
            with self.subTest(bad=bad), self.assertRaises(BoundaryLintError):
                module_name_for_path(bad)  # type: ignore[arg-type]


class TestBoundaryPolicy(unittest.TestCase):
    def test_normalizes_sorts_and_dedupes(self) -> None:
        policy = BoundaryPolicy(("b", " a ", "b"), ["z", "y"])  # type: ignore[arg-type]
        self.assertEqual(policy.public_packages, ("a", "b"))
        self.assertEqual(policy.private_packages, ("y", "z"))

    def test_rejects_empty_string_and_non_iterable(self) -> None:
        for public, private in (
            ((), ("x",)),
            (("x",), ()),
            ("abc", ("x",)),
            (("x",), 5),
            (("x",), ("bad-name",)),
        ):
            with self.subTest(public=public, private=private):
                with self.assertRaises(BoundaryLintError):
                    BoundaryPolicy(public, private)  # type: ignore[arg-type]

    def test_rejects_overlapping_ownership(self) -> None:
        for public, private in (
            (("shared",), ("shared",)),
            (("shared",), ("shared.server",)),
            (("shared.connectors",), ("shared",)),
        ):
            with self.subTest(public=public, private=private):
                with self.assertRaises(BoundaryLintError):
                    BoundaryPolicy(public, private)

    def test_sibling_packages_do_not_overlap(self) -> None:
        policy = BoundaryPolicy(("shared.connectors",), ("shared.server",))
        self.assertTrue(policy.is_public("shared.connectors.http"))
        self.assertFalse(policy.is_public("shared"))
        self.assertEqual(policy.private_owner("shared.server.db"), "shared.server")
        self.assertIsNone(policy.private_owner("shared.connectors"))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            POLICY.public_packages = ()  # type: ignore[misc]


class TestCheckSourceImports(unittest.TestCase):
    def check(self, source: str, module: str = "partner_connectors.client", **kw):
        return check_source(module, source, POLICY, **kw)

    def test_clean_connector_has_no_violations(self) -> None:
        source = (
            "import json\n"
            "from urllib import request\n"
            "from partner_connectors import auth\n"
            "from . import retry\n"
            "import factory_server_extra\n"
            "import partner_core.util\n"
        )
        self.assertEqual(self.check(source), ())

    def test_plain_import_of_private_repo_module(self) -> None:
        result = self.check("import json, factory_server.pricing as p\n")
        self.assertEqual(rules(result), [(PRIVATE_IMPORT, "factory_server.pricing")])
        violation = result[0]
        self.assertEqual((violation.line, violation.column), (1, 1))
        self.assertEqual(violation.path, "partner_connectors.client")
        self.assertEqual(violation.importer, "partner_connectors.client")
        self.assertIn("public repo", violation.message)
        self.assertIn("private repo package 'factory_server'", violation.message)

    def test_from_import_of_private_repo_module(self) -> None:
        result = self.check("x = 1\nfrom factory_server.api import Handler, Client\n")
        self.assertEqual(rules(result), [(PRIVATE_IMPORT, "factory_server.api")])
        self.assertEqual(result[0].line, 2)

    def test_from_import_of_private_submodule_by_name(self) -> None:
        result = self.check("from partner_core import engine, util\n")
        self.assertEqual(rules(result), [(PRIVATE_IMPORT, "partner_core.engine")])

    def test_star_import_checks_only_the_base(self) -> None:
        self.assertEqual(self.check("from partner_core import *\n"), ())
        result = self.check("from factory_server import *\n")
        self.assertEqual(rules(result), [(PRIVATE_IMPORT, "factory_server")])

    def test_nested_and_type_checking_imports_are_reported(self) -> None:
        source = (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    import factory_server.models\n"
            "def load():\n"
            "    import factory_server.jobs\n"
        )
        result = self.check(source)
        self.assertEqual(
            [(v.line, v.column, v.imported) for v in result],
            [(3, 5, "factory_server.models"), (5, 5, "factory_server.jobs")],
        )

    def test_private_repo_modules_are_not_checked(self) -> None:
        source = "import partner_connectors\nimport factory_server.other\n"
        self.assertEqual(self.check(source, module="factory_server.api"), ())

    def test_unowned_modules_are_not_checked(self) -> None:
        self.assertEqual(self.check("import factory_server\n", module="tools.x"), ())

    def test_custom_path_is_reported(self) -> None:
        result = self.check("import factory_server\n", path="src/partner_connectors/client.py")
        self.assertEqual(result[0].path, "src/partner_connectors/client.py")


class TestRelativeImports(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = BoundaryPolicy(("acme.connectors",), ("acme.server",))

    def test_relative_import_resolving_into_private_repo(self) -> None:
        result = check_source(
            "acme.connectors.client", "from ..server import billing\n", self.policy
        )
        self.assertEqual(rules(result), [(PRIVATE_IMPORT, "acme.server")])

    def test_relative_import_of_private_sibling_by_name(self) -> None:
        result = check_source(
            "acme.connectors.client", "from .. import server, connectors\n", self.policy
        )
        self.assertEqual(rules(result), [(PRIVATE_IMPORT, "acme.server")])

    def test_package_init_resolves_one_level_deeper(self) -> None:
        source = "from .. import server\n"
        as_package = check_source(
            "acme.connectors", source, self.policy, is_package=True
        )
        self.assertEqual(rules(as_package), [(PRIVATE_IMPORT, "acme.server")])
        within = check_source("acme.connectors.sub.mod", source, self.policy)
        self.assertEqual(within, ())

    def test_relative_import_above_top_level(self) -> None:
        for source in ("from .... import x\n", "from ....x import y\n"):
            with self.subTest(source=source):
                result = check_source("acme.connectors.client", source, self.policy)
                self.assertEqual(len(result), 1)
                self.assertEqual(result[0].rule, INVALID_RELATIVE_IMPORT)

    def test_dot_import_in_top_level_module_is_invalid(self) -> None:
        policy = BoundaryPolicy(("solo",), ("server",))
        result = check_source("solo", "from . import x\n", policy)
        self.assertEqual(rules(result), [(INVALID_RELATIVE_IMPORT, ".")])
        self.assertEqual(check_source("solo", "from . import x\n", policy, is_package=True), ())


class TestDynamicImports(unittest.TestCase):
    def check(self, source: str) -> tuple[BoundaryViolation, ...]:
        return check_source("partner_connectors.client", source, POLICY)

    def test_literal_dynamic_imports_are_resolved(self) -> None:
        source = (
            "import importlib\n"
            "from importlib import import_module\n"
            "a = importlib.import_module('factory_server.pricing')\n"
            "b = import_module('json')\n"
            "c = __import__('factory_server')\n"
        )
        self.assertEqual(
            rules(self.check(source)),
            [(PRIVATE_IMPORT, "factory_server.pricing"), (PRIVATE_IMPORT, "factory_server")],
        )

    def test_non_literal_dynamic_imports_are_flagged(self) -> None:
        source = (
            "import importlib\n"
            "name = 'factory_server'\n"
            "importlib.import_module(name)\n"
            "__import__(f'{name}.x')\n"
            "importlib.import_module('.relative', 'pkg')\n"
            "importlib.import_module()\n"
        )
        result = self.check(source)
        self.assertEqual([v.rule for v in result], [DYNAMIC_IMPORT] * 4)
        self.assertEqual([v.line for v in result], [3, 4, 5, 6])

    def test_unrelated_calls_are_ignored(self) -> None:
        self.assertEqual(self.check("other.import_module(x)\nprint('factory_server')\n"), ())


class TestInvalidInput(unittest.TestCase):
    def test_syntax_error_is_reported_not_raised(self) -> None:
        result = check_source("partner_connectors.client", "def broken(:\n", POLICY)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].rule, SYNTAX_ERROR)
        self.assertEqual(result[0].line, 1)
        self.assertIn("public repo", result[0].message)

    def test_null_byte_source_is_a_syntax_error(self) -> None:
        result = check_source("partner_connectors.client", "import x\0\n", POLICY)
        self.assertEqual([v.rule for v in result], [SYNTAX_ERROR])

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(BoundaryLintError):
            check_source("partner_connectors.x", b"import x", POLICY)  # type: ignore[arg-type]
        with self.assertRaises(BoundaryLintError):
            check_source("partner_connectors.x", "", {"public": "x"})  # type: ignore[arg-type]
        with self.assertRaises(BoundaryLintError):
            check_source("bad name", "", POLICY)

    def test_empty_source_is_clean(self) -> None:
        self.assertEqual(check_source("partner_connectors.x", "", POLICY), ())


class TestCheckFiles(unittest.TestCase):
    FILES = {
        "src/partner_connectors/__init__.py": "from .. import factory_server\n",
        "src/partner_connectors/client.py": "import factory_server.api\nimport json\n",
        "src/partner_connectors/ok.py": "from . import client\n",
        "src/factory_server/api.py": "import partner_connectors\n",
        "README.md": "import factory_server\n",
        "src/partner_connectors/bad.py": "def (:\n",
    }

    def test_reports_public_repo_violations_across_files(self) -> None:
        result = check_files(self.FILES, POLICY)
        self.assertEqual(
            [(v.path, v.rule) for v in result],
            [
                ("src/partner_connectors/__init__.py", INVALID_RELATIVE_IMPORT),
                ("src/partner_connectors/bad.py", SYNTAX_ERROR),
                ("src/partner_connectors/client.py", PRIVATE_IMPORT),
            ],
        )

    def test_result_is_independent_of_mapping_order(self) -> None:
        expected = check_files(self.FILES, POLICY)
        for order in itertools.permutations(self.FILES.items()):
            self.assertEqual(check_files(dict(order), POLICY), expected)

    def test_rejects_duplicate_modules_and_bad_inputs(self) -> None:
        duplicate = {"src/partner_connectors/x.py": "", "partner_connectors/x.py": ""}
        with self.assertRaises(BoundaryLintError):
            check_files(duplicate, POLICY)
        with self.assertRaises(BoundaryLintError):
            check_files([("a.py", "")], POLICY)  # type: ignore[arg-type]
        with self.assertRaises(BoundaryLintError):
            check_files({"/abs/partner_connectors/x.py": ""}, POLICY)


class TestFormatReport(unittest.TestCase):
    def test_clean_report_is_signed(self) -> None:
        report = format_report(())
        self.assertEqual(
            report,
            "No import boundary violations: the public repo is clean.\n"
            "-- The Ormas team",
        )

    def test_report_lists_sorted_violations(self) -> None:
        result = check_files(
            {
                "partner_connectors/b.py": "import factory_server\n",
                "partner_connectors/a.py": "\n\nimport factory_server.jobs\n",
            },
            POLICY,
        )
        report = format_report(reversed(result))
        lines = report.splitlines()
        self.assertEqual(
            lines[0],
            "2 import boundary violation(s) between the public repo and the private repo:",
        )
        self.assertTrue(lines[1].startswith("  partner_connectors/a.py:3:1: private-import: "))
        self.assertTrue(lines[2].startswith("  partner_connectors/b.py:1:1: private-import: "))
        self.assertEqual(lines[-1], "-- The Ormas team")


if __name__ == "__main__":
    unittest.main()
