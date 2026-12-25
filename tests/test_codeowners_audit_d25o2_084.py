import unittest

from repo_ready.codeowners_audit_d25o2_084 import (
    InvalidOwner,
    audit_codeowners,
    compile_pattern,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def _matches(pattern: str, path: str) -> bool:
    return compile_pattern(pattern).fullmatch(path) is not None


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        text = "# header\n\n*.py @py  # trailing comment\n\\#notes @docs\n"
        rules = parse_codeowners(text)
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [
            (3, "*.py", ("@py",)),
            (4, "\\#notes", ("@docs",)),
        ])
        self.assertTrue(rules[1].matches("#notes"))

    def test_owner_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPatterns(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(_matches("build", "build/out.txt"))
        self.assertTrue(_matches("build", "pkg/build/out.txt"))
        self.assertTrue(_matches("*.md", "docs/guide/intro.md"))

    def test_anchored_matches_only_from_root(self) -> None:
        self.assertTrue(_matches("/build", "build/out.txt"))
        self.assertFalse(_matches("/build", "pkg/build/out.txt"))
        self.assertTrue(_matches("src/app", "src/app/main.py"))
        self.assertFalse(_matches("src/app", "lib/src/app/main.py"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(_matches("docs/", "docs/a/b.md"))
        self.assertTrue(_matches("docs/", "pkg/docs/a.md"))
        self.assertFalse(_matches("docs/", "docs"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(_matches("docs/*", "docs/a.md"))
        self.assertFalse(_matches("docs/*", "docs/sub/a.md"))
        self.assertTrue(_matches("docs/**", "docs/sub/a.md"))
        self.assertTrue(_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(_matches("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(_matches("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(_matches("file?.txt", "file1.txt"))
        self.assertFalse(_matches("file?.txt", "file12.txt"))


class TestResolve(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/ @src\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))
        self.assertEqual(resolve_owners(rules, "tools/x.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@src",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("/src/ @src\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@py",))

    def test_pattern_without_owners_unassigns(self) -> None:
        rules = parse_codeowners("* @all\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_codeowners("/src/ @dev\n", ["src/a.py", "README.md", "./src/b.py"])
        self.assertEqual(report.unowned, ("README.md",))
        self.assertEqual(report.owners["src/b.py"], ("@dev",))
        self.assertEqual(report.coverage_percent, 66.67)

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        text = "* @zed\n*.py @amy @zed\n"
        files = ["b.py", "a.py", "c.txt", "a.py"]
        report = audit_codeowners(text, files)
        self.assertEqual(list(report.owner_counts.items()), [("@amy", 2), ("@zed", 3)])
        self.assertEqual(report, audit_codeowners(text, reversed(files)))

    def test_empty_file_list_is_full_coverage(self) -> None:
        report = audit_codeowners("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})

    def test_dead_rules(self) -> None:
        text = "/docs/ @docs\n*.md @writers\n/missing/ @ghost\n* @all\n"
        report = audit_codeowners(text, ["docs/a.md", "src/main.py"])
        dead = {d.rule.pattern: d.shadowed_by for d in report.dead_rules}
        self.assertEqual(dead, {"/docs/": (4,), "*.md": (4,), "/missing/": ()})
        self.assertTrue(report.dead_rules[0].shadowed)
        self.assertFalse(report.dead_rules[2].shadowed)

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_codeowners("/src/ @dev\n*.md @docs\n", ["src/a.py", "src/a.md"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_codeowners("*.py @ok bad-handle\n/lib/ nobody\n", ["x.py", "lib/y.c"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-handle"), InvalidOwner(2, "nobody")),
        )
        self.assertEqual(report.owners["x.py"], ("@ok",))
        self.assertEqual(report.unowned, ("lib/y.c",))
        self.assertEqual(report.coverage_percent, 50.0)


if __name__ == "__main__":
    unittest.main()
