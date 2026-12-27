import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27o9a_009 import (
    CodeownersRule,
    audit_repository,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_blank_and_comment_only_lines(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(owners_of("*.js @js-owner #note\n", "a.js"), ("@js-owner",))

    def test_hash_token_before_owner_yields_no_owners(self) -> None:
        rules = parse_codeowners("*.js #note @js-owner\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))
        self.assertEqual(owners_of("* @default\n*.js #note @js-owner\n", "a.js"), ())

    def test_inline_comment_is_not_a_validity_failure(self) -> None:
        rules = parse_codeowners("*.js @js #a @@@ not-valid\n")
        self.assertEqual(rules[0].invalid_owners, ())

    def test_escaped_hash_pattern_is_literal(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_hash_inside_word_is_not_a_comment(self) -> None:
        rules = parse_codeowners("*.py @team#1\n")
        self.assertEqual(rules[0].owners, ("@team#1",))
        self.assertEqual(rules[0].invalid_owners, ("@team#1",))


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@octocat", "@my-org/team_1", "dev@example.com"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_handles(self) -> None:
        for token in ("nobody", "@", "@-bad", "@bad-", "@org/", "@" + "a" * 40, "a@b"):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_invalid_line_is_ignored_and_earlier_rule_applies(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_match_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestAnchoring(unittest.TestCase):
    def test_slashless_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("docs", "a/docs/x.md"))
        self.assertTrue(pattern_matches("*.py", "deep/er/x.py"))

    def test_middle_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("docs/api", "docs/api/x.md"))
        self.assertFalse(pattern_matches("docs/api", "pkg/docs/api/x.md"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/out.o"))
        self.assertFalse(pattern_matches("/build", "src/build/out.o"))

    def test_trailing_slash_is_directory_only(self) -> None:
        self.assertTrue(pattern_matches("logs/", "logs/a/b.txt"))
        self.assertFalse(pattern_matches("logs/", "logs"))
        self.assertFalse(pattern_matches("logs/", "logs.txt"))

    def test_unanchored_directory_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("cache/", "x/cache/y.bin"))

    def test_file_pattern_matches_exact_file_only(self) -> None:
        self.assertTrue(pattern_matches("/Makefile", "Makefile"))
        self.assertFalse(pattern_matches("/Makefile", "sub/Makefile"))
        self.assertFalse(pattern_matches("Makefile.in", "Makefile"))

    def test_star_does_not_cross_directories(self) -> None:
        self.assertTrue(pattern_matches("/src/*.py", "src/a.py"))
        self.assertFalse(pattern_matches("/src/*.py", "src/sub/a.py"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(pattern_matches("/**/test", "a/b/test/x.py"))
        self.assertTrue(pattern_matches("docs/**", "docs/a/b/c.md"))
        self.assertTrue(pattern_matches("**/logs", "x/logs/y"))

    def test_question_mark_matches_one_non_slash_char(self) -> None:
        self.assertTrue(pattern_matches("file?.txt", "d/file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file12.txt"))

    def test_final_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/guide.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/build/deep.md"))

    def test_empty_pattern_matches_nothing(self) -> None:
        self.assertFalse(pattern_matches("/", "a"))


class TestDeadRules(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported(self) -> None:
        audit = audit_repository("*.py @py\n* @all\n", ["a.py", "b.txt"])
        self.assertIn(("shadowed", 1), [(i.kind, i.line) for i in audit.issues])
        self.assertFalse(any(i.kind == "shadowed" and i.line == 2 for i in audit.issues))

    def test_partially_used_rule_is_not_dead(self) -> None:
        audit = audit_repository("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual([i for i in audit.issues if i.kind == "shadowed"], [])

    def test_rule_matching_no_tracked_path_is_not_reported_as_shadowed(self) -> None:
        audit = audit_repository("/nothing/ @x\n", ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["unowned"])

    def test_duplicate_rule_is_dead(self) -> None:
        audit = audit_repository("/a/ @x\n/a/ @y\n", ["a/f"])
        self.assertEqual([(i.kind, i.line) for i in audit.issues], [("shadowed", 1)])
        self.assertEqual(audit.owned, ("a/f",))

    def test_invalid_rule_is_not_reported_as_shadowed(self) -> None:
        audit = audit_repository("* @ok\n*.md @docs bad\n", ["a.md"])
        self.assertEqual([(i.kind, i.line) for i in audit.issues], [("invalid-owner", 2)])
        self.assertEqual(audit.owned, ("a.md",))


class TestAudit(unittest.TestCase):
    def test_invalid_owner_handles_reported_with_line(self) -> None:
        audit = audit_repository("* @ok\n*.md @docs bad @org/\n", ["a.md"])
        issues = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(issues, [(2, "invalid-owner")])
        self.assertIn("bad", audit.issues[0].message)
        self.assertIn("@org/", audit.issues[0].message)

    def test_unowned_files_listed_and_reported(self) -> None:
        audit = audit_repository("*.py @py\n", ["a.py", "README.md", "b.go"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("README.md", "b.go"))
        self.assertEqual(
            [(i.kind, i.message) for i in audit.issues if i.kind == "unowned"],
            [("unowned", "README.md"), ("unowned", "b.go")],
        )
        self.assertFalse(audit.ok)

    def test_explicitly_cleared_path_is_unowned(self) -> None:
        audit = audit_repository("* @default\n/vendor/\n", ["vendor/x.c", "src/m.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertEqual(audit.owned, ("src/m.c",))

    def test_owner_counts_are_per_file_and_sorted(self) -> None:
        content = "* @zed\n*.py @alpha @org/beta\n/docs/ @alpha\n"
        audit = audit_repository(content, ["b.py", "a.py", "docs/x.md", "z.txt", "docs/y.py"])
        self.assertEqual(
            list(audit.owner_counts.items()),
            [("@alpha", 4), ("@org/beta", 2), ("@zed", 1)],
        )
        self.assertEqual(list(audit.owner_counts), sorted(audit.owner_counts))

    def test_owner_counts_ignore_unowned_files(self) -> None:
        audit = audit_repository("*.py @py\n/vendor/\n", ["a.py", "vendor/b.py", "c.txt"])
        self.assertEqual(audit.owner_counts, {"@py": 1})

    def test_coverage_fraction_and_percent(self) -> None:
        audit = audit_repository("*.py @py\n", ["a.py", "b.py", "c.txt", "d.txt"])
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)
        self.assertEqual(audit.total, 4)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        audit = audit_repository("*.py @py\n", ["a.py", "b.py", "c.py", "d.txt", "e.txt", "f.txt"])
        self.assertEqual(audit.coverage_percent, 50.0)
        audit = audit_repository("*.py @py\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_empty_tracked_set_is_fully_covered(self) -> None:
        audit = audit_repository("*.py @py\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.owner_counts, {})
        self.assertTrue(audit.ok)

    def test_paths_are_deduplicated_and_normalized(self) -> None:
        audit = audit_repository("*.py @py\n", ["./a.py", "a.py", "dir\\b.py"])
        self.assertEqual(audit.owned, ("a.py", "dir/b.py"))
        self.assertEqual(audit.owner_counts, {"@py": 2})

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a\n*.py @b\n"
        first = audit_repository(content, ["x.py", "y.txt", "a.py"])
        second = audit_repository(content, ["a.py", "y.txt", "x.py"])
        self.assertEqual(first, second)

    def test_absolute_and_escaping_paths_rejected(self) -> None:
        for bad in ("/etc/passwd", "../x", "C:\\x"):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                normalize_path(bad)


class TestAuditIssueOrder(unittest.TestCase):
    def test_issues_sorted_by_line_then_kind(self) -> None:
        content = "*.py @py bad\n* @all\n*.md @x\n*.md @y\n"
        audit = audit_repository(content, ["a.py", "b.md"])
        keys = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(keys, sorted(keys, key=lambda k: (k[0], k[1])))
        self.assertIn((1, "invalid-owner"), keys)
        self.assertIn((3, "shadowed"), keys)


if __name__ == "__main__":
    unittest.main()
