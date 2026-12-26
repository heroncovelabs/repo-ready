import unittest

from repo_ready.codeowners_audit_d26o8b_033 import (
    InvalidOwner,
    audit_codeowners,
    is_valid_owner,
    matching_rule,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# global owners\n\n*  @org/core  # trailing comment\n\\#notes.md @scribe\n"
        )
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [
            (3, "*", ("@org/core",)),
            (4, "#notes.md", ("@scribe",)),
        ])

    def test_owner_handle_validation(self) -> None:
        for owner in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "@a--b", "not-an-email@"):
            self.assertFalse(is_valid_owner(owner), owner)


class TestMatching(unittest.TestCase):
    def owners(self, text: str, path: str) -> tuple[str, ...]:
        return resolve_owners(parse_codeowners(text), path)

    def test_last_match_wins(self) -> None:
        text = "* @all\n*.js @js\n/src/ @src\n"
        self.assertEqual(self.owners(text, "README.md"), ("@all",))
        self.assertEqual(self.owners(text, "lib/app.js"), ("@js",))
        self.assertEqual(self.owners(text, "src/app.js"), ("@src",))

    def test_precedence_follows_file_order_not_specificity(self) -> None:
        text = "/src/app.js @specific\n* @all\n"
        self.assertEqual(self.owners(text, "src/app.js"), ("@all",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(self.owners("build @build\n", "build/out.txt"), ("@build",))
        self.assertEqual(self.owners("build @build\n", "pkg/build/out.txt"), ("@build",))
        self.assertEqual(self.owners("logs/ @ops\n", "app/logs/a.log"), ("@ops",))
        self.assertEqual(self.owners("*.md @docs\n", "a/b/guide.md"), ("@docs",))

    def test_anchored_pattern_only_matches_from_root(self) -> None:
        self.assertEqual(self.owners("/build @build\n", "build/out.txt"), ("@build",))
        self.assertEqual(self.owners("/build @build\n", "pkg/build/out.txt"), ())
        self.assertEqual(self.owners("apps/web @web\n", "apps/web/index.ts"), ("@web",))
        self.assertEqual(self.owners("apps/web @web\n", "x/apps/web/index.ts"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertEqual(self.owners("logs/ @ops\n", "logs"), ())
        self.assertEqual(self.owners("logs/ @ops\n", "logs/a.log"), ("@ops",))

    def test_glob_wildcards(self) -> None:
        self.assertEqual(self.owners("docs/* @docs\n", "docs/a.md"), ("@docs",))
        self.assertEqual(self.owners("docs/* @docs\n", "docs/sub/a.md"), ())
        self.assertEqual(self.owners("docs/** @docs\n", "docs/sub/a.md"), ("@docs",))
        self.assertEqual(self.owners("**/tests @qa\n", "a/b/tests/t.py"), ("@qa",))
        self.assertEqual(self.owners("src/**/*.py @py\n", "src/a/b/m.py"), ("@py",))
        self.assertEqual(self.owners("src/**/*.py @py\n", "src/m.py"), ("@py",))
        self.assertEqual(self.owners("file?.txt @f\n", "file1.txt"), ("@f",))
        self.assertEqual(self.owners("file?.txt @f\n", "file10.txt"), ())

    def test_rule_without_owners_unassigns(self) -> None:
        text = "* @all\n/vendor/\n"
        self.assertEqual(self.owners(text, "vendor/lib.c"), ())
        rule = matching_rule(parse_codeowners(text), "vendor/lib.c")
        self.assertIsNotNone(rule)
        self.assertEqual(rule.line, 2)


class TestAudit(unittest.TestCase):
    FILES = ["src/app.py", "./src/util.py", "docs/index.md", "README.md", "tools/x.sh"]

    def test_unowned_files_and_coverage(self) -> None:
        rules = parse_codeowners("/src/ @dev\ndocs/ @writer dev@example.com\n")
        report = audit_codeowners(rules, self.FILES)
        self.assertEqual(report.unowned, ("README.md", "tools/x.sh"))
        self.assertEqual(report.coverage_percent, 60.0)
        self.assertEqual(report.owners_by_path["src/util.py"], ("@dev",))

    def test_owner_counts_are_deterministic(self) -> None:
        rules = parse_codeowners("* @zed\n/src/ @dev @zed\ndocs/ @alpha\n")
        report = audit_codeowners(rules, self.FILES)
        shuffled = audit_codeowners(rules, list(reversed(self.FILES)))
        self.assertEqual(report, shuffled)
        self.assertEqual(list(report.owner_file_counts.items()), [
            ("@alpha", 1), ("@dev", 2), ("@zed", 4),
        ])
        self.assertEqual(report.coverage_percent, 100.0)

    def test_dead_rules_shadowed_and_unmatched(self) -> None:
        rules = parse_codeowners("/src/app.py @a\n*.rb @ruby\n/src/ @dev\n* @all\n")
        report = audit_codeowners(rules, ["src/app.py", "README.md"])
        self.assertEqual(
            [(dead.rule.line, dead.reason) for dead in report.dead_rules],
            [(1, "shadowed"), (2, "no-match"), (3, "shadowed")],
        )

    def test_invalid_owner_handles_reported_and_ignored(self) -> None:
        rules = parse_codeowners("* @good not_a_handle\n/tools/ bad\n")
        report = audit_codeowners(rules, ["README.md", "tools/x.sh"])
        self.assertEqual(report.invalid_owners, (
            InvalidOwner(1, "not_a_handle"), InvalidOwner(2, "bad"),
        ))
        self.assertEqual(report.owners_by_path["README.md"], ("@good",))
        self.assertEqual(report.unowned, ("tools/x.sh",))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_empty_file_list(self) -> None:
        report = audit_codeowners(parse_codeowners("* @all\n"), [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
