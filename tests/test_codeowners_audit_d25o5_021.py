import unittest

from repo_ready.codeowners_audit_d25o5_021 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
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
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/web/ @web\n*.js @js\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_later_rule_without_owners_unassigns(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.py"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @default\n*.md not-a-handle\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        rule = OwnerRule(1, "build/", ("@b",))
        self.assertFalse(rule.anchored)
        self.assertTrue(rule.matches("build/out.o"))
        self.assertTrue(rule.matches("pkg/build/out.o"))

    def test_leading_slash_anchors_to_root(self) -> None:
        rule = OwnerRule(1, "/build/", ("@b",))
        self.assertTrue(rule.anchored)
        self.assertTrue(rule.matches("build/out.o"))
        self.assertFalse(rule.matches("pkg/build/out.o"))

    def test_inner_slash_anchors_to_root(self) -> None:
        rule = OwnerRule(1, "docs/api", ("@d",))
        self.assertTrue(rule.anchored)
        self.assertTrue(rule.matches("docs/api/index.md"))
        self.assertFalse(rule.matches("src/docs/api/index.md"))

    def test_directory_prefix_requires_directory(self) -> None:
        rule = OwnerRule(1, "logs/", ("@l",))
        self.assertTrue(rule.matches("logs/a.txt"))
        self.assertFalse(rule.matches("logs"))

    def test_single_star_does_not_cross_slash(self) -> None:
        rule = OwnerRule(1, "docs/*", ("@d",))
        self.assertTrue(rule.matches("docs/readme.md"))
        self.assertFalse(rule.matches("docs/api/readme.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(OwnerRule(1, "*.py", ()).matches("a/b/c.py"))
        self.assertTrue(OwnerRule(1, "file?.txt", ()).matches("file1.txt"))
        self.assertFalse(OwnerRule(1, "file?.txt", ()).matches("file10.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(OwnerRule(1, "**/logs", ()).matches("a/b/logs/x"))
        self.assertTrue(OwnerRule(1, "src/**/test_*.py", ()).matches("src/test_a.py"))
        self.assertTrue(OwnerRule(1, "src/**/test_*.py", ()).matches("src/x/y/test_a.py"))
        self.assertTrue(OwnerRule(1, "docs/**", ()).matches("docs/a/b.md"))
        self.assertFalse(OwnerRule(1, "docs/**", ()).matches("other/docs/a.md"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@bad-", "@org/", "@" + "a" * 40, "dev@local"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "* @default\n"  # 1: still wins README.md because line 5 is ignored
        "*.py @py\n"  # 2
        "/src/ @src @py\n"  # 3
        "/legacy/ @old\n"  # 4: matches nothing
        "*.md bogus\n"  # 5: invalid owner
        "/vendor/\n"  # 6: explicitly unowned
    )
    PATHS = ["src/app.py", "tools/run.py", "README.md", "vendor/lib.py", "src/app.py"]

    def test_resolves_owners_and_unowned(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            report.owners,
            {
                "README.md": ("@default",),
                "src/app.py": ("@src", "@py"),
                "tools/run.py": ("@py",),
                "vendor/lib.py": (),
            },
        )
        self.assertEqual(report.unowned, ("vendor/lib.py",))

    def test_reports_dead_rules(self) -> None:
        report = audit_coverage("* @default\n*.py @py\n/legacy/ @old\n", ["a.py", "b.py"])
        rules = report.rules
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[0], "shadowed", (2,)), DeadRule(rules[2], "unmatched")),
        )

    def test_rule_winning_any_path_is_live(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            [(dead.rule.line, dead.reason) for dead in report.dead_rules],
            [(4, "unmatched")],
        )

    def test_reports_invalid_owners(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(report.invalid_owners, (InvalidOwner(5, "bogus"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(report.owner_counts, (("@py", 2), ("@default", 1), ("@src", 1)))
        self.assertEqual(report.coverage_percent, 75.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        first = audit_coverage(self.CONTENT, self.PATHS)
        second = audit_coverage(self.CONTENT, list(reversed(self.PATHS)))
        self.assertEqual(first, second)
        self.assertEqual(list(first.owners), sorted(first.owners))

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# empty\n", ["a.txt", "b/c.txt"])
        self.assertEqual(report.unowned, ("a.txt", "b/c.txt"))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_counts, ())

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100.0)

    def test_coverage_is_rounded(self) -> None:
        report = audit_coverage("/a/ @a\n", ["a/x", "b/y", "c/z"])
        self.assertEqual(report.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
