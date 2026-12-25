import unittest

from repo_ready.codeowners_audit_d24e1_327 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# heading\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                Rule(3, "*.py", ("@py",)),
                Rule(4, "docs/", ("@org/docs", "dev@example.com")),
                Rule(5, "\\#notes", ("@me",)),
                Rule(6, "/empty", ()),
            ),
        )
        self.assertTrue(rules[2].matches("#notes"))

    def test_owner_handles(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "dev@localhost", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))

    def test_precedence_depends_on_order(self) -> None:
        content = "/src/ @src\n*.js @js\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))

    def test_unanchored_matches_at_any_depth(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "build"), ())

    def test_anchored_matches_only_at_root(self) -> None:
        content = "/build/ @root\napps/web @web\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@root",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())
        self.assertEqual(owners_of(content, "apps/web/index.ts"), ("@web",))
        self.assertEqual(owners_of(content, "x/apps/web/index.ts"), ())

    def test_glob_wildcards(self) -> None:
        content = "docs/* @docs\n**/logs @logs\nsrc/**/test_?.py @qa\nassets/** @art\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/sub/a.md"), ())
        self.assertEqual(owners_of(content, "a/b/logs/x.log"), ("@logs",))
        self.assertEqual(owners_of(content, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/pkg/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/pkg/test_ab.py"), ())
        self.assertEqual(owners_of(content, "assets/img/logo.png"), ("@art",))

    def test_invalid_rule_is_ignored_and_empty_rule_unowns(self) -> None:
        content = "* @all\n*.md not-a-handle\n/vendor/\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(
            "/src/ @dev\n*.md @docs @dev\n",
            ["src/a.py", "./README.md", "tools/run.sh", "Makefile", "src/a.py"],
        )
        self.assertEqual(report.unowned, ("Makefile", "tools/run.sh"))
        self.assertEqual(report.owners["README.md"], ("@docs", "@dev"))
        self.assertEqual(report.owner_file_counts, {"@dev": 2, "@docs": 1})
        self.assertEqual(list(report.owner_file_counts), ["@dev", "@docs"])
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_rounding_and_empty(self) -> None:
        report = audit_coverage("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)
        self.assertEqual(audit_coverage("", ["x"]).coverage_percent, 0.0)

    def test_dead_rules(self) -> None:
        content = "*.py @py\n/src/ @src\n/missing/ @ghost\n"
        report = audit_coverage(content, ["src/a.py", "src/b.txt"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(Rule(1, "*.py", ("@py",)), (2,)),
                DeadRule(Rule(3, "/missing/", ("@ghost",)), ()),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("*.py @py\n/src/ @src\n", ["src/a.py", "lib/b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @ok bad-handle\n/docs/ @org/ @docs\n", ["docs/a.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-handle"), InvalidOwner(2, "@org/")),
        )
        self.assertEqual(report.unowned, ("docs/a.md",))
        self.assertEqual(report.dead_rules, ())

    def test_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a\n/src/ @b\n"
        files = ["src/x", "z", "src/y", "a"]
        self.assertEqual(audit_coverage(content, files), audit_coverage(content, files[::-1]))


if __name__ == "__main__":
    unittest.main()
