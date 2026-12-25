import unittest

from repo_ready.codeowners_audit_d25o6a_057 import (
    DeadRule,
    InvalidOwner,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        text = "# header\n\n*.py @py  # trailing comment\n\\#notes @docs\n"
        rules = parse_codeowners(text)
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [
            (3, "*.py", ("@py",)),
            (4, "#notes", ("@docs",)),
        ])

    def test_owner_handles(self) -> None:
        for owner in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "not-an-email@", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(owner), owner)


class TestMatching(unittest.TestCase):
    def owners(self, text: str, path: str) -> tuple[str, ...]:
        return resolve_owners(parse_codeowners(text), path)

    def test_last_match_wins(self) -> None:
        text = "* @all\n*.js @js\n/web/ @web\n"
        self.assertEqual(self.owners(text, "README.md"), ("@all",))
        self.assertEqual(self.owners(text, "lib/a.js"), ("@js",))
        self.assertEqual(self.owners(text, "web/a.js"), ("@web",))

    def test_precedence_depends_on_order(self) -> None:
        text = "/web/ @web\n*.js @js\n"
        self.assertEqual(self.owners(text, "web/a.js"), ("@js",))

    def test_unanchored_matches_at_any_depth(self) -> None:
        text = "build/ @build\nconfig.yml @cfg\n"
        self.assertEqual(self.owners(text, "build/out.txt"), ("@build",))
        self.assertEqual(self.owners(text, "pkg/build/out.txt"), ("@build",))
        self.assertEqual(self.owners(text, "a/b/config.yml"), ("@cfg",))

    def test_anchored_matches_only_at_root(self) -> None:
        text = "/build/ @build\ndocs/api @api\n"
        self.assertEqual(self.owners(text, "build/out.txt"), ("@build",))
        self.assertEqual(self.owners(text, "pkg/build/out.txt"), ())
        self.assertEqual(self.owners(text, "docs/api/index.md"), ("@api",))
        self.assertEqual(self.owners(text, "src/docs/api/index.md"), ())

    def test_trailing_slash_requires_directory(self) -> None:
        text = "logs/ @ops\n"
        self.assertEqual(self.owners(text, "logs"), ())
        self.assertEqual(self.owners(text, "logs/today.log"), ("@ops",))

    def test_glob_wildcards(self) -> None:
        text = "docs/* @docs\n/src/**/test_*.py @qa\nfile?.txt @q\n"
        self.assertEqual(self.owners(text, "docs/intro.md"), ("@docs",))
        self.assertEqual(self.owners(text, "docs/guide/intro.md"), ())
        self.assertEqual(self.owners(text, "src/test_a.py"), ("@qa",))
        self.assertEqual(self.owners(text, "src/x/y/test_a.py"), ("@qa",))
        self.assertEqual(self.owners(text, "src/x/a.py"), ())
        self.assertEqual(self.owners(text, "deep/file1.txt"), ("@q",))
        self.assertEqual(self.owners(text, "file10.txt"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        text = "* @all\n*.py nobody\n"
        self.assertEqual(self.owners(text, "a.py"), ("@all",))

    def test_rule_without_owners_unassigns(self) -> None:
        text = "* @all\n/vendor/\n"
        self.assertEqual(self.owners(text, "vendor/lib.c"), ())


class TestAudit(unittest.TestCase):
    TEXT = (
        "*.md @docs\n"        # 1: shadowed by line 4 for every .md file
        "/src/ @core\n"       # 2
        "*.rs @rust\n"        # 3: matches nothing
        "*.md @writers\n"     # 4
        "/src/cli.py @cli bad-handle\n"  # 5: invalid owner
        "/src/gen/\n"         # 6: explicitly unowned
    )
    FILES = ["src/app.py", "src/cli.py", "README.md", "docs/guide.md",
             "src/gen/out.py", "Makefile", "src/app.py"]

    def setUp(self) -> None:
        self.report = audit_codeowners(self.TEXT, self.FILES)

    def test_owners_by_file(self) -> None:
        self.assertEqual(self.report.owners_by_file, {
            "Makefile": (),
            "README.md": ("@writers",),
            "docs/guide.md": ("@writers",),
            "src/app.py": ("@core",),
            "src/cli.py": ("@core",),
            "src/gen/out.py": (),
        })

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("Makefile", "src/gen/out.py"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.TEXT)
        self.assertEqual(self.report.dead_rules, (
            DeadRule(rules[0], "shadowed"),
            DeadRule(rules[2], "no-match"),
        ))

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(5, "bad-handle"),))

    def test_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_file_counts, {"@core": 2, "@writers": 2})
        self.assertEqual(list(self.report.owner_file_counts), ["@core", "@writers"])
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_deterministic_regardless_of_input_order(self) -> None:
        reordered = audit_codeowners(parse_codeowners(self.TEXT), reversed(self.FILES))
        self.assertEqual(reordered, self.report)

    def test_empty_file_list(self) -> None:
        report = audit_codeowners("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules[0].reason, "no-match")


if __name__ == "__main__":
    unittest.main()
