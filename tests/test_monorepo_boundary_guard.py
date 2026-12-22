"""Tests for the monorepo boundary guard."""

from __future__ import annotations

import dataclasses
import unittest

from repo_ready.monorepo_boundary_guard import BoundaryViolation, checkMonorepoBoundaries

FORBIDDEN = "forbidden-edge"
RELATIVE = "cross-package-relative-import"

RULES = {
    "core": {"path": "packages/core", "allow": []},
    "api": {"path": "packages/api", "allow": ["core"]},
    "web-ui": {"path": "packages/web", "forbid": ["core"]},
}


def check(path: str, source: str, rules=RULES) -> list[tuple[int, str, str, str]]:
    return [
        (v.line, v.kind, v.target_package, v.imported)
        for v in checkMonorepoBoundaries({path: source}, rules)
    ]


class AbsoluteImportTests(unittest.TestCase):
    def test_allowed_and_external_imports_are_clean(self):
        source = "import os\nimport core.models\nfrom core import x\nimport api\n"
        self.assertEqual(check("packages/api/main.py", source), [])

    def test_record_fields(self):
        result = checkMonorepoBoundaries(
            {"packages/core/a.py": "\nfrom api.routes import handler\n"}, RULES
        )
        self.assertEqual(
            result,
            [
                BoundaryViolation(
                    "packages/core/a.py", 2, FORBIDDEN, "core", "api", "api.routes.handler"
                )
            ],
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result[0].line = 3

    def test_forbid_list_and_default_module_name(self):
        self.assertEqual(
            check("packages/web/a.py", "import core, api\n"),
            [(1, FORBIDDEN, "core", "core")],
        )
        self.assertEqual(
            check("packages/core/a.py", "from web_ui import *\n"),
            [(1, FORBIDDEN, "web-ui", "web_ui")],
        )

    def test_forbid_wins_over_allow(self):
        rules = {
            "a": {"path": "a", "allow": ["b"], "forbid": ["b"]},
            "b": {"path": "b"},
        }
        self.assertEqual(check("a/m.py", "import b\n", rules), [(1, FORBIDDEN, "b", "b")])

    def test_nested_and_type_checking_imports_count(self):
        source = "if TYPE_CHECKING:\n    import api\ndef f():\n    import api\n"
        self.assertEqual([row[0] for row in check("packages/core/a.py", source)], [2, 4])

    def test_namespace_modules_use_longest_prefix(self):
        rules = {
            "base": {"path": "libs/base", "modules": ["acme"], "allow": []},
            "pay": {"path": "libs/pay", "modules": ["acme.pay"]},
        }
        self.assertEqual(
            check("libs/base/a.py", "from acme import pay, util\nimport acmeish\n", rules),
            [(1, FORBIDDEN, "pay", "acme.pay")],
        )


class RelativeImportTests(unittest.TestCase):
    def test_allowed_edge_is_still_flagged_as_relative(self):
        self.assertEqual(
            check("packages/api/main.py", "from ..core import models\n"),
            [(1, RELATIVE, "core", "..core.models")],
        )

    def test_forbidden_edge_yields_both_records(self):
        self.assertEqual(
            check("packages/core/sub/a.py", "from ... import api\n"),
            [(1, RELATIVE, "api", "...api"), (1, FORBIDDEN, "api", "...api")],
        )

    def test_within_package_and_unowned_targets_are_clean(self):
        source = (
            "from . import x\nfrom .. import y\nfrom ..sibling import z\n"
            "from ...scripts import tool\nfrom .......... import gone\n"
        )
        self.assertEqual(check("packages/core/sub/__init__.py", source), [])

    def test_nested_package_path_is_its_own_package(self):
        rules = {"outer": {"path": "p"}, "inner": {"path": "p/inner"}}
        self.assertEqual(
            check("p/a.py", "from .inner import x\n", rules),
            [(1, RELATIVE, "inner", ".inner.x")],
        )


class DeterminismAndInputTests(unittest.TestCase):
    def test_results_are_sorted_deduplicated_and_order_independent(self):
        files = {
            "packages/core/b.py": "import api; import api\n",
            "packages\\core\\a.py": "import web_ui\nimport api\n",
        }
        first = checkMonorepoBoundaries(files, RULES)
        second = checkMonorepoBoundaries(dict(reversed(list(files.items()))), RULES)
        self.assertEqual(first, second)
        self.assertEqual(
            [(v.path, v.line, v.target_package) for v in first],
            [
                ("packages/core/a.py", 1, "web-ui"),
                ("packages/core/a.py", 2, "api"),
                ("packages/core/b.py", 1, "api"),
            ],
        )

    def test_unowned_and_non_python_files_are_not_parsed(self):
        files = {"scripts/x.py": "def (", "packages/core/README.md": "import api"}
        self.assertEqual(checkMonorepoBoundaries(files, RULES), [])
        self.assertEqual(checkMonorepoBoundaries({}, {}), [])

    def test_byte_order_mark_is_accepted(self):
        self.assertEqual(len(check("packages/core/a.py", "\ufeffimport api\n")), 1)

    def test_syntax_error_names_path_but_not_contents(self):
        with self.assertRaises(ValueError) as caught:
            check("packages/core/a.py", "token = 'hunter2' (\n")
        self.assertIn("packages/core/a.py", str(caught.exception))
        self.assertNotIn("hunter2", str(caught.exception))

    def test_invalid_files_are_rejected(self):
        for files in (
            ["packages/core/a.py"],
            {"/abs/a.py": ""},
            {"../a.py": ""},
            {"C:\\a.py": ""},
            {"a.py": b""},
            {"a.py": "", "./a.py": ""},
        ):
            with self.subTest(files=files), self.assertRaises(ValueError):
                checkMonorepoBoundaries(files, RULES)

    def test_invalid_rules_are_rejected(self):
        for rules in (
            [],
            {"": {"path": "a"}},
            {"a": {}},
            {"a": {"path": "."}},
            {"a": {"path": "a", "deny": []}},
            {"a": {"path": "a", "allow": "a"}},
            {"a": {"path": "a", "forbid": ["typo"]}},
            {"a": {"path": "a", "modules": ["not valid"]}},
            {"a": {"path": "a"}, "b": {"path": "a/"}},
            {"a": {"path": "a"}, "b": {"path": "b", "modules": ["a"]}},
        ):
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                checkMonorepoBoundaries({}, rules)


if __name__ == "__main__":
    unittest.main()
