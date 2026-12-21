import contextlib
import io
import json
import os
import tempfile
import unittest

from repo_ready.dead_module_candidate_finder import (
    find_dead_module_candidates as find,
    main,
    scan_directory,
)

BASE = {
    "src/pkg/__init__.py": "",
    "src/pkg/cli.py": "from . import core\nfrom .util import helper\n",
    "src/pkg/core.py": "import pkg.deep.leaf\n",
    "src/pkg/util.py": "def helper(): pass\n",
    "src/pkg/deep/__init__.py": "",
    "src/pkg/deep/leaf.py": "",
    "src/pkg/dead.py": "import pkg.core\n",
    "tests/test_core.py": "from pkg import core\n",
    "tests/test_dead.py": "import pkg.dead\n",
    "tests/test_nothing.py": "import os\n",
}


class TestFinder(unittest.TestCase):
    def test_entrypoint_reachability(self) -> None:
        r = find(BASE, entrypoints=["pkg.cli"])
        self.assertEqual(r.dead_modules, ("pkg.dead",))
        self.assertIn("pkg.deep.leaf", r.reachable_modules)
        self.assertIn("pkg.deep", r.reachable_modules)
        self.assertIn("pkg", r.reachable_modules)

    def test_orphaned_tests(self) -> None:
        r = find(BASE, entrypoints=["pkg.cli"])
        self.assertEqual(r.orphaned_tests, ("tests/test_dead.py", "tests/test_nothing.py"))

    def test_allowlist_module_and_path(self) -> None:
        r = find(BASE, entrypoints=["pkg.cli"], allowlist=["pkg.dead"])
        self.assertEqual(r.dead_modules, ())
        self.assertEqual(r.orphaned_tests, ("tests/test_nothing.py",))
        r = find(BASE, entrypoints=["pkg.cli"], allowlist=["src/pkg/dead.py", "tests/test_n*"])
        self.assertEqual(r.dead_modules, ())
        self.assertEqual(r.orphaned_tests, ())

    def test_no_entrypoints_everything_dead(self) -> None:
        r = find(BASE)
        self.assertEqual(len(r.dead_modules), 7)

    def test_main_module_is_root(self) -> None:
        files = {
            "src/p/__init__.py": "",
            "src/p/__main__.py": "from p import a\n",
            "src/p/a.py": "",
        }
        self.assertEqual(find(files).dead_modules, ())

    def test_relative_and_dynamic_imports(self) -> None:
        files = {
            "src/p/__init__.py": "",
            "src/p/a.py": "import importlib\nimportlib.import_module('p.b')\n__import__('p.c')\n",
            "src/p/b.py": "",
            "src/p/c.py": "",
            "src/p/d.py": "from .. import x\n",
        }
        r = find(files, entrypoints=["p.a"])
        self.assertEqual(r.dead_modules, ("p.d",))

    def test_from_import_submodule(self) -> None:
        files = {"src/p/__init__.py": "", "src/p/a.py": "from p import b\n", "src/p/b.py": ""}
        self.assertEqual(find(files, entrypoints=["p.a"]).dead_modules, ())

    def test_unparsable_is_conservative(self) -> None:
        files = {"src/p/a.py": "def (:\n", "src/p/b.py": ""}
        r = find(files)
        self.assertEqual(r.unparsable, ("src/p/a.py",))
        self.assertEqual(r.dead_modules, ("p.b",))

    def test_conftest_not_orphaned_and_deterministic(self) -> None:
        files = dict(BASE)
        files["tests/conftest.py"] = ""
        a = find(files, entrypoints=["pkg.cli"])
        b = find(dict(reversed(list(files.items()))), entrypoints=["pkg.cli"])
        self.assertEqual(a, b)
        self.assertNotIn("tests/conftest.py", a.orphaned_tests)

    def test_scan_directory_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for rel, text in BASE.items():
                full = os.path.join(d, rel)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "w", encoding="utf-8") as fh:
                    fh.write(text)
            self.assertEqual(scan_directory(d, ["pkg.cli"]).dead_modules, ("pkg.dead",))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([d, "--entrypoint", "pkg.cli", "--json"])
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(out.getvalue())["dead_modules"], ["pkg.dead"])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(
                    [d, "--entrypoint", "pkg.cli", "--allow", "pkg.dead",
                     "--allow", "tests/test_[dn]*"]
                )
            self.assertEqual(code, 0)
            self.assertEqual(out.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
