import unittest

from repo_ready.codeowners_audit_d25o2_197 import (
    DeadRule,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owner_rule,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    rule = resolve_owner_rule(parse_codeowners(content), path)
    return rule.owners if rule else ()


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py-team  # trailing\n\\#notes @a\n")
        self.assertEqual(
            rules,
            (OwnerRule(3, "*.py", ("@py-team",)), OwnerRule(4, "#notes", ("@a",))),
        )

    def test_owner_handles(self) -> None:
        for token in ("@alice", "@org/team-x", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@a" + "b" * 39):
            self.assertFalse(is_valid_owner(token), token)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "app.js"))
        self.assertTrue(match_pattern("*.js", "web/src/app.js"))
        self.assertTrue(match_pattern("build/", "pkg/build/out.o"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(match_pattern("/build/", "build/out.o"))
        self.assertFalse(match_pattern("/build/", "pkg/build/out.o"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_and_wildcards(self) -> None:
        self.assertTrue(match_pattern("/src/", "src/a/b/c.py"))
        self.assertFalse(match_pattern("/src/", "src"))
        self.assertTrue(match_pattern("docs/*", "docs/readme.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/intro.md"))
        self.assertTrue(match_pattern("docs/**", "docs/guide/intro.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_owner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@py",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@everyone",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        content = "/src/ @core\n/src/generated/\n"
        report = audit_coverage(
            content, ["src/a.py", "src/generated/x.py", "README.md", "src/b.py"]
        )
        self.assertEqual(report.unowned, ("README.md", "src/generated/x.py"))
        self.assertEqual(report.owners_by_path, {"src/a.py": ("@core",), "src/b.py": ("@core",)})
        self.assertEqual(report.coverage_percent, 50.0)

    def test_dead_rules(self) -> None:
        content = "*.py @py\n* @everyone\n/vendor/ @vendor\n"
        report = audit_coverage(content, ["app.py", "README.md"])
        rules = parse_codeowners(content)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[0], "shadowed"), DeadRule(rules[2], "unmatched")),
        )

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @ok bad-handle @-nope\n", ["a.txt"])
        self.assertEqual(report.invalid_owners, ((1, "bad-handle"), (1, "@-nope")))
        self.assertEqual(report.unowned, ("a.txt",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @zed\n*.py @amy @zed\n"
        paths = ["b.py", "a.py", "notes.md", "a.py"]
        report = audit_coverage(content, paths)
        self.assertEqual(list(report.owner_counts.items()), [("@amy", 2), ("@zed", 3)])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(audit_coverage(content, reversed(paths)), report)

    def test_coverage_rounding_and_empty_input(self) -> None:
        report = audit_coverage("/a/ @x\n", ["a/1", "b/2", "c/3"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
