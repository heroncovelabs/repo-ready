import unittest

from repo_ready.codeowners_audit_d25o2_021 import (
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_full_line_and_blank_comments_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_is_not_an_owner(self) -> None:
        rule = parse_codeowners("*.js @js-owner #This is an inline comment.\n")[0]
        self.assertEqual(rule.owners, ("@js-owner",))
        self.assertEqual(rule.invalid_owners, ())

    def test_inline_comment_without_owner_leaves_rule_unowned(self) -> None:
        rule = parse_codeowners("*.js #no owner here\n")[0]
        self.assertEqual(rule.owners, ())
        self.assertEqual(rule.invalid_owners, ())

    def test_inline_comment_words_are_not_reported_as_invalid_owners(self) -> None:
        report = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(report.issues, ())
        self.assertEqual(report.assignments, (("a.js", ("@js-owner",)),))

    def test_escaped_hash_pattern_is_a_pattern(self) -> None:
        rule = parse_codeowners("\\#notes @docs\n")[0]
        self.assertEqual(rule.pattern, "\\#notes")
        self.assertTrue(pattern_matches(rule.pattern, "#notes"))

    def test_normalize_path_rejects_outside_repository(self) -> None:
        self.assertEqual(normalize_path("./src/a.py"), "src/a.py")
        for bad in ("/etc/passwd", "../x", "a//b", "", "a/./b"):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                normalize_path(bad)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py-team\n"
        self.assertEqual(owners_of(content, "a.py"), ("@py-team",))
        self.assertEqual(owners_of(content, "a.md"), ("@everyone",))

    def test_earlier_rule_does_not_override_later_one(self) -> None:
        content = "/src/ @first\n/src/ @second\n"
        self.assertEqual(owners_of(content, "src/x.py"), ("@second",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        content = "* @team\nvendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "app.c"), ("@team",))

    def test_later_invalid_rule_is_ignored_for_resolution(self) -> None:
        content = "* @team\n*.py not-an-owner\n"
        self.assertEqual(owners_of(content, "a.py"), ("@team",))

    def test_no_matching_rule_returns_empty(self) -> None:
        self.assertEqual(owners_of("/docs/ @docs\n", "src/a.py"), ())


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.log", "a/b/c/x.log"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/out.o"))
        self.assertFalse(pattern_matches("/build", "src/build/out.o"))

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "x/docs/api/index.md"))

    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build/", "pkg/build/out.o"))
        self.assertFalse(pattern_matches("build/", "build"))  # dir-only: not a file

    def test_anchored_directory_matches_only_at_root(self) -> None:
        self.assertTrue(pattern_matches("/build/", "build/out.o"))
        self.assertFalse(pattern_matches("/build/", "pkg/build/out.o"))

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertFalse(pattern_matches("/src", "srcs/a.py"))
        self.assertFalse(pattern_matches("docs/api", "docs/apis/a.md"))

    def test_single_star_matches_direct_children_of_directory_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/guide.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/build/troubleshooting.md"))

    def test_star_and_question_do_not_cross_slash(self) -> None:
        self.assertFalse(pattern_matches("src/*.py", "src/pkg/a.py"))
        self.assertTrue(pattern_matches("a?c.txt", "x/abc.txt"))
        self.assertFalse(pattern_matches("a?c.txt", "x/a/c.txt"))

    def test_double_star_forms(self) -> None:
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(pattern_matches("logs/**", "logs/a/b.txt"))
        self.assertFalse(pattern_matches("logs/**", "logs"))
        self.assertTrue(pattern_matches("a/**/z", "a/z"))
        self.assertTrue(pattern_matches("a/**/z", "a/b/c/z"))


class TestAudit(unittest.TestCase):
    def test_dead_rule_fully_overridden_is_reported_as_shadowed(self) -> None:
        content = "/src/ @old\n/src/ @new\n"
        report = audit_codeowners(content, ["src/a.py"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(1, "shadowed")])
        self.assertEqual(report.dead_rules, (1,))

    def test_rule_matching_no_file_is_reported_as_unmatched(self) -> None:
        report = audit_codeowners("/gone/ @team\n", ["src/a.py"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(1, "unmatched")])

    def test_rule_that_wins_for_some_file_is_not_dead(self) -> None:
        content = "* @all\n*.py @py\n"
        report = audit_codeowners(content, ["a.py", "b.md"])
        self.assertEqual(report.issues, ())
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles_are_reported_with_line(self) -> None:
        content = "*.py @good\n*.go @bad_user\n*.rs bob\n*.c @org/ok-team\n"
        report = audit_codeowners(content, ["a.py", "b.go", "c.rs", "d.c"])
        invalid = [(i.line, i.kind) for i in report.issues if i.kind == "invalid-owner"]
        self.assertEqual(invalid, [(2, "invalid-owner"), (3, "invalid-owner")])
        self.assertEqual(dict(report.assignments)["b.go"], ())
        self.assertEqual(dict(report.assignments)["d.c"], ("@org/ok-team",))

    def test_is_valid_owner_forms(self) -> None:
        self.assertTrue(is_valid_owner("@octo-cat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        for bad in ("@-x", "@x-", "@a--b", "bob", "@org/", "@" + "a" * 40):
            with self.subTest(token=bad):
                self.assertFalse(is_valid_owner(bad))

    def test_unowned_files_are_listed_and_block_ok(self) -> None:
        report = audit_codeowners("/src/ @team\n", ["src/a.py", "README.md"])
        self.assertEqual(report.unowned, ("README.md",))
        self.assertEqual(dict(report.assignments)["README.md"], ())
        self.assertFalse(report.ok)

    def test_clean_repository_is_ok(self) -> None:
        report = audit_codeowners("* @team\n", ["a", "b/c"])
        self.assertTrue(report.ok)


class TestCounts(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zeta\n*.py @alpha @zeta\n/docs/ @alpha\n"
        files = ["b.py", "a.py", "docs/x.md", "z.md", "docs/y.py"]
        first = audit_codeowners(content, files)
        second = audit_codeowners(content, list(reversed(files)))
        self.assertEqual(first, second)
        self.assertEqual(
            first.owner_counts,
            (("@alpha", 4), ("@zeta", 3)),
        )

    def test_unowned_files_are_not_counted_for_any_owner(self) -> None:
        report = audit_codeowners("*.py @py\n", ["a.py", "b.md"])
        self.assertEqual(report.owner_counts, (("@py", 1),))

    def test_coverage_percentage_is_rounded_to_two_decimals(self) -> None:
        report = audit_codeowners("*.py @py\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(len(report.owned), 1)
        self.assertEqual(report.total, 3)

    def test_full_and_empty_coverage(self) -> None:
        self.assertEqual(audit_codeowners("* @t\n", ["a", "b"]).coverage_percent, 100.0)
        self.assertEqual(audit_codeowners("", []).coverage_percent, 100.0)
        self.assertEqual(audit_codeowners("", ["a"]).coverage_percent, 0.0)

    def test_duplicate_paths_are_counted_once(self) -> None:
        report = audit_codeowners("* @t\n", ["a.py", "./a.py"])
        self.assertEqual(report.total, 1)
        self.assertEqual(report.owner_counts, (("@t", 1),))


if __name__ == "__main__":
    unittest.main()
