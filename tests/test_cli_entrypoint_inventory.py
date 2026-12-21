import unittest

from repo_ready.cli_entrypoint_inventory import (
    build_cli_inventory,
    module_candidates,
    parse_console_scripts,
    render_inventory_markdown,
    scan_argparse,
)

PYPROJECT = """
[project]
name = "demo"

[project.scripts]
zeta = "demo.cli:main"
alpha = "demo.tool:run [extra2, extra1]"

[project.gui-scripts]
demo-gui = "demo.gui:start"

[project.entry-points."demo.plugins"]
p1 = "demo.plugins:one"

[tool.poetry.scripts]
poet = "demo.poet:go"
"""

SRC = '''
import argparse

def main():
    parser = argparse.ArgumentParser(prog="demo", description="Demo tool")
    parser.add_argument("path")
    parser.add_argument("files", nargs="*")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--out-dir", required=True)
    sub = parser.add_subparsers(dest="cmd")
    build = sub.add_parser("build", help="Build it")
    build.add_argument("--fast", dest="quick")
'''


class ParseScriptsTests(unittest.TestCase):
    def test_groups_and_sorting(self):
        scripts, issues = parse_console_scripts(PYPROJECT)
        self.assertEqual(issues, ())
        keys = [(s.group, s.name) for s in scripts]
        self.assertEqual(keys, sorted(keys))
        self.assertIn(("console_scripts", "alpha"), keys)
        self.assertIn(("gui_scripts", "demo-gui"), keys)
        self.assertIn(("demo.plugins", "p1"), keys)
        self.assertEqual(keys.count(("console_scripts", "poet")), 1)

    def test_extras_and_attr(self):
        scripts, _ = parse_console_scripts(PYPROJECT)
        alpha = next(s for s in scripts if s.name == "alpha")
        self.assertEqual(alpha.module, "demo.tool")
        self.assertEqual(alpha.attr, "run")
        self.assertEqual(alpha.extras, ("extra1", "extra2"))

    def test_invalid_toml(self):
        scripts, issues = parse_console_scripts("[project\n")
        self.assertEqual(scripts, ())
        self.assertTrue(issues[0].startswith("pyproject.toml: invalid TOML"))

    def test_bad_targets(self):
        text = '[project.scripts]\na = 3\nb = "not a target!"\nc = "ok.mod:f"\n'
        scripts, issues = parse_console_scripts(text)
        self.assertEqual([s.name for s in scripts], ["c"])
        self.assertEqual(len(issues), 2)

    def test_no_project(self):
        self.assertEqual(parse_console_scripts(""), ((), ()))

    def test_scripts_not_table(self):
        _, issues = parse_console_scripts('[project]\nscripts = "x"\n')
        self.assertEqual(len(issues), 1)


class ScanArgparseTests(unittest.TestCase):
    def test_parser_and_subcommand(self):
        parsers, issues = scan_argparse(SRC)
        self.assertEqual(issues, ())
        self.assertEqual(
            [(p.name, p.kind) for p in parsers], [("demo", "parser"), ("build", "subcommand")]
        )
        main = parsers[0]
        self.assertEqual(main.description, "Demo tool")
        by_dest = {a.dest: a for a in main.arguments}
        self.assertTrue(by_dest["path"].positional and by_dest["path"].required)
        self.assertFalse(by_dest["files"].required)
        self.assertEqual(by_dest["verbose"].flags, ("-v", "--verbose"))
        self.assertTrue(by_dest["out_dir"].required)
        self.assertEqual(parsers[1].description, "Build it")
        self.assertEqual(parsers[1].arguments[0].dest, "quick")

    def test_syntax_error(self):
        parsers, issues = scan_argparse("def (:")
        self.assertEqual(parsers, ())
        self.assertEqual(len(issues), 1)

    def test_no_parser(self):
        self.assertEqual(scan_argparse("x = 1\n"), ((), ()))

    def test_deterministic(self):
        self.assertEqual(scan_argparse(SRC), scan_argparse(SRC))


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.sources = {
            "src/demo/cli.py": SRC,
            "src/demo/tool/__init__.py": "x = 1\n",
            "demo/gui.py": "def (",
        }

    def test_resolution_and_issues(self):
        inv = build_cli_inventory(PYPROJECT, self.sources)
        self.assertEqual(inv.resolved["console_scripts:zeta"], "src/demo/cli.py")
        self.assertEqual(inv.resolved["console_scripts:alpha"], "src/demo/tool/__init__.py")
        self.assertEqual(len(inv.parsers["src/demo/cli.py"]), 2)
        self.assertTrue(any("demo.poet" in i for i in inv.issues))
        self.assertTrue(any(i.startswith("demo/gui.py: cannot parse") for i in inv.issues))
        self.assertEqual(list(inv.issues), sorted(inv.issues))

    def test_no_sources(self):
        inv = build_cli_inventory(PYPROJECT)
        self.assertEqual(inv.resolved, {})
        self.assertEqual(len(inv.issues), 5)

    def test_to_dict(self):
        data = build_cli_inventory(PYPROJECT, self.sources).to_dict()
        zeta = next(s for s in data["scripts"] if s["name"] == "zeta")
        self.assertEqual(zeta["path"], "src/demo/cli.py")
        self.assertEqual(data["parsers"]["src/demo/cli.py"][0]["name"], "demo")

    def test_module_candidates(self):
        self.assertEqual(module_candidates("a.b")[0], "a/b.py")
        self.assertIn("src/a/b/__init__.py", module_candidates("a.b"))

    def test_markdown(self):
        inv = build_cli_inventory(PYPROJECT, self.sources)
        md = render_inventory_markdown(inv)
        self.assertTrue(md.startswith("# CLI entrypoint inventory"))
        self.assertIn("| zeta | console_scripts | demo.cli:main | src/demo/cli.py |", md)
        self.assertIn("## Issues", md)
        self.assertEqual(md, render_inventory_markdown(build_cli_inventory(PYPROJECT, self.sources)))

    def test_markdown_empty(self):
        md = render_inventory_markdown(build_cli_inventory(""))
        self.assertIn("No console scripts declared.", md)


if __name__ == "__main__":
    unittest.main()
