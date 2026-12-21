import unittest

from repo_ready.symbol_blast_radius_estimator import (
    CallSite,
    estimate_blast_radius,
    module_name,
)

SOURCES = {
    "src/pkg/__init__.py": "",
    "src/pkg/core.py": "def f():\n    return 1\n",
    "src/pkg/mid.py": "from pkg.core import f\n\nx = f()\n",
    "src/pkg/top.py": "from . import mid\n\nmid.x\n",
    "src/pkg/alone.py": "import os\n",
    "src/pkg/broken.py": "def (:\n",
    "tests/test_mid.py": "import pkg.mid\n",
    "tests/test_alone.py": "import pkg.alone\n",
    "tests/test_core.py": "import pkg.core as c\n\nc.f()\n",
}


class TestBlastRadius(unittest.TestCase):
    def test_module_name(self) -> None:
        self.assertEqual(module_name("src/pkg/__init__.py"), "pkg")
        self.assertEqual(module_name("src/pkg/core.py"), "pkg.core")
        self.assertEqual(module_name("tools/x.py"), "tools.x")
        with self.assertRaises(ValueError):
            module_name("a.txt")

    def test_transitive(self) -> None:
        r = estimate_blast_radius(SOURCES, ["src/pkg/core.py"])
        self.assertEqual(r.affected_modules, ("src/pkg/mid.py", "src/pkg/top.py"))
        self.assertEqual(r.affected_tests, ("tests/test_core.py", "tests/test_mid.py"))
        self.assertEqual(r.unparsable, ("src/pkg/broken.py",))

    def test_call_sites(self) -> None:
        r = estimate_blast_radius(SOURCES, ["src/pkg/core.py"])
        self.assertEqual(
            r.call_sites,
            (
                CallSite("src/pkg/mid.py", 3, "pkg.core", "f"),
                CallSite("tests/test_core.py", 3, "pkg.core", "f"),
            ),
        )

    def test_isolated_and_order_independent(self) -> None:
        a = estimate_blast_radius(SOURCES, ["src/pkg/alone.py", "src/pkg/core.py"])
        b = estimate_blast_radius(dict(reversed(list(SOURCES.items()))), ["src/pkg/core.py", "src/pkg/alone.py"])
        self.assertEqual(a, b)
        self.assertIn("tests/test_alone.py", a.affected_tests)

    def test_dotted_call_and_parent_package(self) -> None:
        src = {
            "src/pkg/__init__.py": "",
            "src/pkg/core.py": "def f():\n    pass\n",
            "app.py": "import pkg.core\n\npkg.core.f()\n",
            "app2.py": "from pkg.core import f\n",
        }
        r = estimate_blast_radius(src, ["src/pkg/core.py"])
        self.assertEqual(r.call_sites, (CallSite("app.py", 3, "pkg.core", "f"),))
        r = estimate_blast_radius(src, ["src/pkg/__init__.py"])
        self.assertEqual(r.affected_modules, ("app.py", "app2.py"))

    def test_leaf_has_no_radius(self) -> None:
        r = estimate_blast_radius(SOURCES, ["tests/test_mid.py"])
        self.assertEqual(r.affected_modules + r.affected_tests, ())

    def test_cycle_terminates(self) -> None:
        src = {"a.py": "import b\n", "b.py": "import a\n"}
        r = estimate_blast_radius(src, ["a.py"])
        self.assertEqual(r.affected_modules, ("b.py",))

    def test_invalid_inputs(self) -> None:
        for bad in ([], ["missing.py"], ["/abs.py"], ["../x.py"], [""], [3]):
            with self.assertRaises(ValueError, msg=str(bad)):
                estimate_blast_radius(SOURCES, bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            estimate_blast_radius(SOURCES, "src/pkg/core.py")
        with self.assertRaises(ValueError):
            estimate_blast_radius({"a.py": 1}, ["a.py"])  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
