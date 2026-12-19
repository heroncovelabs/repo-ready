import json
import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.deprecated_api_inventory import (
    CATEGORIES,
    RULES,
    Finding,
    inventory_deprecated_apis,
    scan_source,
)

RESULT_KEYS = {
    "files_scanned",
    "files_with_findings",
    "total_findings",
    "category_totals",
    "rule_totals",
    "findings",
    "parse_errors",
}
FINDING_KEYS = {
    "path",
    "line",
    "column",
    "citation",
    "rule_id",
    "category",
    "symbol",
    "message",
    "upgrade",
}


def scan(source: str) -> list[Finding]:
    return scan_source(textwrap.dedent(source), "mod.py")


def hits(source: str) -> list[tuple[int, str, str]]:
    return [(f.line, f.rule_id, f.symbol) for f in scan(source)]


class TestRuleTable(unittest.TestCase):
    def test_rule_ids_and_targets_are_unique(self) -> None:
        ids = [rule.rule_id for rule in RULES]
        self.assertEqual(len(ids), len(set(ids)))
        keys = [(rule.kind, rule.target) for rule in RULES]
        self.assertEqual(len(keys), len(set(keys)))

    def test_every_rule_has_category_and_upgrade(self) -> None:
        for rule in RULES:
            self.assertIn(rule.category, CATEGORIES)
            self.assertIn(rule.kind, {"module", "symbol", "method", "call"})
            self.assertTrue(rule.message)
            self.assertTrue(rule.upgrade)


class TestModuleRules(unittest.TestCase):
    def test_plain_and_aliased_imports(self) -> None:
        self.assertEqual(
            hits(
                """\
                import imp
                import distutils.core as dc
                import os, asyncore
                """
            ),
            [(1, "DEP001", "imp"), (2, "DEP002", "distutils.core"), (3, "DEP003", "asyncore")],
        )

    def test_from_imports_of_module_and_submodule(self) -> None:
        self.assertEqual(
            hits(
                """\
                from distutils.util import strtobool
                from xml.etree import cElementTree
                from xml.etree import ElementTree
                from pkg_resources import resource_filename
                """
            ),
            [
                (1, "DEP002", "distutils.util"),
                (2, "DEP012", "xml.etree.cElementTree"),
                (4, "FWK001", "pkg_resources"),
            ],
        )

    def test_prefix_match_requires_dotted_boundary(self) -> None:
        self.assertEqual(hits("import imputils\nimport noseless\nimport cgi_tools\n"), [])

    def test_relative_imports_are_ignored(self) -> None:
        self.assertEqual(hits("from . import imp\nfrom .distutils import x\n"), [])


class TestSymbolRules(unittest.TestCase):
    def test_attribute_chain_and_from_import_alias(self) -> None:
        self.assertEqual(
            hits(
                """\
                import datetime
                from datetime import datetime as dt
                a = datetime.datetime.utcnow()
                b = dt.utcfromtimestamp(0)
                c = datetime.datetime.now()
                """
            ),
            [
                (3, "DEP101", "datetime.datetime.utcnow"),
                (4, "DEP102", "datetime.datetime.utcfromtimestamp"),
            ],
        )

    def test_bare_name_from_import(self) -> None:
        self.assertEqual(
            hits(
                """\
                from collections import Mapping
                from pickle import loads as unpickle
                isinstance(x, Mapping)
                unpickle(data)
                """
            ),
            [(3, "DEP110", "collections.Mapping"), (4, "UNS004", "pickle.loads")],
        )

    def test_module_alias(self) -> None:
        self.assertEqual(
            hits("import logging as log\nlog.warn('x')\nlog.warning('y')\n"),
            [(2, "DEP106", "logging.warn")],
        )

    def test_unimported_names_do_not_match_module_symbols(self) -> None:
        # ``os`` is never imported, so ``os.system`` cannot be resolved to it.
        self.assertEqual(hits("os = make()\n"), [])
        self.assertEqual(hits("from mylib import os\nos.system('x')\n"), [])

    def test_framework_symbols(self) -> None:
        self.assertEqual(
            hits(
                """\
                from django.conf.urls import url
                from django.utils.translation import ugettext_lazy as _
                urlpatterns = [url(r'^$', view)]
                label = _('Name')
                """
            ),
            [
                (3, "FWK101", "django.conf.urls.url"),
                (4, "FWK105", "django.utils.translation.ugettext_lazy"),
            ],
        )

    def test_builtins_eval_and_exec(self) -> None:
        self.assertEqual(
            hits("eval(expr)\nexec(code)\n"),
            [(1, "UNS001", "eval"), (2, "UNS002", "exec")],
        )

    def test_builtin_shadowed_by_import_is_not_flagged(self) -> None:
        self.assertEqual(hits("from sandbox import eval\neval(expr)\n"), [])

    def test_store_context_is_ignored(self) -> None:
        self.assertEqual(hits("import tempfile\ntempfile.mktemp = None\n"), [])

    def test_reference_without_call_is_flagged(self) -> None:
        self.assertEqual(
            hits("import os\nrunner = os.system\n"), [(2, "UNS006", "os.system")]
        )


class TestMethodAndCallRules(unittest.TestCase):
    def test_unittest_method_aliases(self) -> None:
        found = scan(
            """\
            class T:
                def test(self):
                    self.assertEquals(1, 1)
                    self.assertEqual(1, 1)
                    self.failUnless(True)
            """
        )
        self.assertEqual(
            [(f.line, f.column, f.rule_id, f.upgrade) for f in found],
            [(3, 9, "DEP201", "assertEqual"), (5, 9, "DEP207", "assertTrue")],
        )

    def test_subprocess_shell_true(self) -> None:
        self.assertEqual(
            hits(
                """\
                import subprocess
                from subprocess import Popen
                subprocess.run(cmd, shell=True)
                Popen(cmd, shell=True)
                subprocess.run(cmd, shell=False)
                subprocess.run(cmd)
                subprocess.run(cmd, shell=flag)
                """
            ),
            [(3, "UNS101", "subprocess.run"), (4, "UNS101", "subprocess.Popen")],
        )

    def test_yaml_load_requires_loader(self) -> None:
        self.assertEqual(
            hits(
                """\
                import yaml
                yaml.load(text)
                yaml.load(text, Loader=yaml.SafeLoader)
                yaml.load(text, yaml.SafeLoader)
                yaml.safe_load(text)
                """
            ),
            [(2, "UNS102", "yaml.load")],
        )


class TestScanSource(unittest.TestCase):
    def test_finding_citation_and_dict(self) -> None:
        (finding,) = scan_source("x = 1\nimport imp\n", "pkg/a.py")
        self.assertEqual(finding.citation, "pkg/a.py:2")
        self.assertEqual(finding.column, 1)
        data = finding.to_dict()
        self.assertEqual(set(data), FINDING_KEYS)
        self.assertEqual(data["upgrade"], "importlib")
        self.assertEqual(data["category"], "deprecated-stdlib")

    def test_multiple_findings_on_one_line_are_ordered_by_column(self) -> None:
        found = scan("import os, pickle\nos.system(pickle.loads(b))\n")
        self.assertEqual(
            [(f.line, f.column, f.rule_id) for f in found],
            [(2, 1, "UNS006"), (2, 11, "UNS004")],
        )

    def test_clean_and_empty_sources(self) -> None:
        self.assertEqual(scan_source(""), [])
        self.assertEqual(hits("import json\njson.loads('{}')\n"), [])

    def test_syntax_error_is_raised(self) -> None:
        with self.assertRaises(SyntaxError):
            scan_source("def broken(:\n")


class TestInventory(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "repo"
        self.root.mkdir()

    def write(self, rel: str, text: str | bytes) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            path.write_bytes(text)
        else:
            path.write_text(text, encoding="utf-8")
        return path

    def test_happy_path_report(self) -> None:
        self.write("app/main.py", "import os\n\nos.system('ls')\n")
        self.write("app/legacy.py", "import imp\nfrom django.utils.encoding import force_text\n"
                   "force_text(b)\n")
        self.write("clean.py", "print('ok')\n")
        self.write("README.md", "import imp\n")

        result = inventory_deprecated_apis(self.root)

        self.assertEqual(set(result), RESULT_KEYS)
        self.assertEqual(result["files_scanned"], 3)
        self.assertEqual(result["files_with_findings"], 2)
        self.assertEqual(result["total_findings"], 3)
        self.assertEqual(
            result["category_totals"],
            {"deprecated-stdlib": 1, "deprecated-framework": 1, "unsafe-pattern": 1},
        )
        self.assertEqual(result["rule_totals"], {"DEP001": 1, "FWK102": 1, "UNS006": 1})
        self.assertEqual(
            [f["citation"] for f in result["findings"]],
            ["app/legacy.py:1", "app/legacy.py:3", "app/main.py:3"],
        )
        self.assertEqual(
            result["findings"][1]["upgrade"], "django.utils.encoding.force_str"
        )
        self.assertEqual(result["parse_errors"], [])

    def test_empty_directory(self) -> None:
        result = inventory_deprecated_apis(self.root)
        self.assertEqual(result["files_scanned"], 0)
        self.assertEqual(result["total_findings"], 0)
        self.assertEqual(result["category_totals"], dict.fromkeys(CATEGORIES, 0))
        self.assertEqual(result["rule_totals"], {})
        self.assertEqual(result["findings"], [])

    def test_parse_errors_are_reported_not_raised(self) -> None:
        self.write("bad.py", "def broken(:\n")
        self.write("latin.py", b"x = '\xff'\n")
        self.write("good.py", "import imp\n")

        result = inventory_deprecated_apis(self.root)

        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual([e["path"] for e in result["parse_errors"]], ["bad.py", "latin.py"])
        self.assertEqual(result["parse_errors"][0]["line"], 1)
        self.assertEqual(result["parse_errors"][1]["message"], "not valid UTF-8")
        self.assertEqual(result["total_findings"], 1)

    def test_skipped_directories(self) -> None:
        for name in (".git", "__pycache__", ".venv", "venv", "node_modules", ".tox"):
            self.write(f"{name}/x.py", "import imp\n")
        self.write("src/x.py", "import imp\n")

        result = inventory_deprecated_apis(self.root)

        self.assertEqual([f["path"] for f in result["findings"]], ["src/x.py"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_not_followed(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        outside = Path(tmp.name)
        (outside / "x.py").write_text("import imp\n", encoding="utf-8")
        try:
            os.symlink(outside, self.root / "linkdir")
            os.symlink(outside / "x.py", self.root / "link.py")
        except OSError:
            self.skipTest("cannot create symlinks")

        result = inventory_deprecated_apis(self.root)

        self.assertEqual(result["files_scanned"], 0)
        self.assertEqual(result["findings"], [])

    def test_output_is_deterministic_and_json_serializable(self) -> None:
        self.write("b.py", "import pickle\npickle.load(f)\neval(s)\n")
        self.write("a.py", "import asyncio\nasyncio.get_event_loop()\n")

        first = inventory_deprecated_apis(self.root)
        second = inventory_deprecated_apis(str(self.root))

        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertEqual(
            [f["citation"] for f in first["findings"]], ["a.py:2", "b.py:2", "b.py:3"]
        )

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            inventory_deprecated_apis(self.root / "missing")
        file_root = self.write("file.py", "")
        with self.assertRaises(NotADirectoryError):
            inventory_deprecated_apis(file_root)


if __name__ == "__main__":
    unittest.main()
