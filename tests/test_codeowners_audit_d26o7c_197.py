import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d26o7c_197 import (
    audit_codeowners_coverage,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    pattern_matches,
    resolve_owner,
    resolve_owners_for_files,
)

SAMPLE = """
# global owners
*       @everyone
docs/   @docs-team
/src/**/*.py @py-dev
*.md    @writer
# trailing comment
"""


class TestParse(unittest.TestCase):
    def test_skips_blank_and_comment_lines_and_keeps_line_numbers(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual([r.line for r in rules], [3, 4, 5, 6])
        self.assertEqual(rules[0].pattern, "*")
        self.assertEqual(rules[0].owners, ("@everyone",))

    def test_inline_comment_ends_line(self) -> None:
        rules = parse_codeowners("/a.py @x # note @y\n")
        self.assertEqual(rules[0].owners, ("@x",))

    def test_pattern_without_owners_is_kept(self) -> None:
        rules = parse_codeowners("build/\n")
        self.assertEqual(rules[0].owners, ())

    def test_escaped_hash_pattern(self) -> None:
        rules = parse_codeowners("\\#notes @x\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertTrue(pattern_matches("\\#notes", "#notes"))

    def test_empty_content_has_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), ())

    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_codeowners(None)  # type: ignore[arg-type]


class TestOwnerValidation(unittest.TestCase):
    def test_valid_forms(self) -> None:
        for token in ("@octocat", "@my-org/core", "dev@example.com", "@a/b.c_d"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_forms(self) -> None:
        for token in ("octocat", "@-bad", "@bad-", "@a--b", "@org/", "nobody", "@"):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_username_length_boundary(self) -> None:
        self.assertTrue(is_valid_owner("@" + "a" * 39))
        self.assertFalse(is_valid_owner("@" + "a" * 40))

    def test_invalid_owner_reported_and_rule_skipped(self) -> None:
        content = "*.py @good\n*.py notanowner\n"
        audit = audit_codeowners_coverage(content, ["a.py"])
        self.assertEqual(resolve_owner(audit.rules, "a.py"), ("@good",))
        kinds = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(kinds, [(2, "invalid-owner")])


class TestNormalizePath(unittest.TestCase):
    def test_normalizes_separators_and_dot_segments(self) -> None:
        self.assertEqual(normalize_path("src\\pkg\\a.py"), "src/pkg/a.py")
        self.assertEqual(normalize_path("./src//a.py"), "src/a.py")

    def test_rejects_malformed_paths(self) -> None:
        for bad in ("", "   ", "/abs/a.py", "C:/x", "../x", "a/../../b", "."):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    normalize_path(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path(None)  # type: ignore[arg-type]


class TestPatternMatching(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.md", "README.md"))
        self.assertTrue(pattern_matches("*.md", "docs/guide/intro.md"))
        self.assertFalse(pattern_matches("*.md", "docs/intro.txt"))

    def test_anchored_matches_only_from_root(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/out.o"))
        self.assertFalse(pattern_matches("/build", "src/build/out.o"))
        self.assertTrue(pattern_matches("src/app.py", "src/app.py"))
        self.assertFalse(pattern_matches("src/app.py", "x/src/app.py"))

    def test_directory_pattern_covers_contents(self) -> None:
        self.assertTrue(pattern_matches("docs/", "docs/a/b.txt"))
        self.assertTrue(pattern_matches("docs", "docs/a.txt"))
        self.assertTrue(pattern_matches("docs/", "x/docs/a.txt"))

    def test_star_final_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.txt"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/a.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(pattern_matches("/src/**/*.py", "src/a.py"))
        self.assertTrue(pattern_matches("/src/**/*.py", "src/x/y/a.py"))
        self.assertFalse(pattern_matches("/src/**/*.py", "lib/a.py"))

    def test_question_mark_does_not_cross_slash(self) -> None:
        self.assertTrue(pattern_matches("a?c.txt", "abc.txt"))
        self.assertFalse(pattern_matches("a?c.txt", "a/c.txt"))

    def test_empty_pattern_matches_nothing(self) -> None:
        self.assertFalse(pattern_matches("/", "a.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual(resolve_owner(rules, "README.md"), ("@writer",))
        self.assertEqual(resolve_owner(rules, "docs/x.txt"), ("@docs-team",))
        self.assertEqual(resolve_owner(rules, "src/a/b.py"), ("@py-dev",))
        self.assertEqual(resolve_owner(rules, "lib/z.rs"), ("@everyone",))

    def test_later_rule_overrides_earlier_for_same_path(self) -> None:
        rules = parse_codeowners("* @a\n/x.py @b\n*.py @c\n")
        self.assertEqual(resolve_owner(rules, "x.py"), ("@c",))

    def test_resolve_owners_for_file_list(self) -> None:
        rules = parse_codeowners(SAMPLE)
        resolved = resolve_owners_for_files(rules, ["README.md", "lib/z.rs", "docs\\x.txt", "lib/z.rs"])
        self.assertEqual(
            resolved,
            {
                "README.md": ("@writer",),
                "docs/x.txt": ("@docs-team",),
                "lib/z.rs": ("@everyone",),
            },
        )
        self.assertEqual(list(resolved), ["README.md", "docs/x.txt", "lib/z.rs"])

    def test_resolve_owners_for_empty_list(self) -> None:
        self.assertEqual(resolve_owners_for_files(parse_codeowners(SAMPLE), []), {})

    def test_no_matching_rule_returns_empty(self) -> None:
        rules = parse_codeowners("/only @a\n")
        self.assertEqual(resolve_owner(rules, "other.py"), ())

    def test_winning_rule_without_owners_unowns_path(self) -> None:
        rules = parse_codeowners("* @a\nvendor/\n")
        self.assertEqual(resolve_owner(rules, "vendor/lib.c"), ())
        self.assertEqual(resolve_owner(rules, "main.c"), ("@a",))


class TestAudit(unittest.TestCase):
    def test_owner_counts_and_coverage(self) -> None:
        content = "* @team\n*.py @py\n"
        audit = audit_codeowners_coverage(
            content, ["a.py", "b.py", "c.txt", "a.py", "dir\\d.txt"]
        )
        self.assertEqual(audit.owned, ("a.py", "b.py", "c.txt", "dir/d.txt"))
        self.assertEqual(audit.unowned, ())
        self.assertEqual(audit.owner_counts, (("@py", 2), ("@team", 2)))
        self.assertEqual(audit.total, 4)
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertTrue(audit.ok)

    def test_unowned_files_detected(self) -> None:
        content = "/src/ @core\n"
        audit = audit_codeowners_coverage(content, ["src/a.py", "README.md"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, Fraction(50))
        self.assertFalse(audit.ok)
        self.assertEqual(audit.owner_counts, (("@core", 1),))

    def test_rule_without_owners_leaves_paths_unowned(self) -> None:
        audit = audit_codeowners_coverage("* @a\nvendor/\n", ["vendor/x.c", "m.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertEqual(audit.owned, ("m.c",))

    def test_shadowed_dead_rule_reported_with_overriding_line(self) -> None:
        content = "*.py @early\n*.py @late\n"
        audit = audit_codeowners_coverage(content, ["a.py", "b.py"])
        self.assertEqual(len(audit.issues), 1)
        issue = audit.issues[0]
        self.assertEqual((issue.line, issue.kind), (1, "shadowed"))
        self.assertIn("line(s) 2", issue.message)

    def test_rule_matching_nothing_is_not_reported_as_shadowed(self) -> None:
        audit = audit_codeowners_coverage("/nothing/ @a\n", ["a.py"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.unowned, ("a.py",))

    def test_invalid_owner_issue_lists_tokens(self) -> None:
        audit = audit_codeowners_coverage("*.py @ok bad1 bad2\n", ["a.py"])
        self.assertEqual(len(audit.issues), 1)
        self.assertEqual(audit.issues[0].kind, "invalid-owner")
        self.assertIn("bad1, bad2", audit.issues[0].message)
        self.assertEqual(audit.unowned, ("a.py",))

    def test_empty_tracked_list_has_full_coverage(self) -> None:
        audit = audit_codeowners_coverage("* @a\n", [])
        self.assertEqual(audit.total, 0)
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.owner_counts, ())
        self.assertTrue(audit.ok)

    def test_invalid_tracked_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners_coverage("* @a\n", ["../escape.py"])


if __name__ == "__main__":
    unittest.main()
