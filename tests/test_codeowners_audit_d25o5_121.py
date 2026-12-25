import unittest

from repo_ready.codeowners_audit_d25o5_121 import (
    DeadRule,
    audit_ownership,
    is_valid_owner,
    match_pattern,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)

SAMPLE = """\
# global fallback
* @global

docs/ @docs-team
*.md @md-user
/docs/*.md @root-doc   # trailing comment
src/**/x.py dev@example.com
"""

FILES = [
    "README.md",
    "docs/a.md",
    "docs/sub/b.md",
    "src/x.py",
    "src/app/x.py",
    "build/out.bin",
    "notes/readme.txt",
]


class TestParse(unittest.TestCase):
    def test_comments_blank_lines_and_line_numbers(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual([r.line for r in rules], [2, 4, 5, 6, 7])
        self.assertEqual(rules[0].pattern, "*")
        self.assertEqual(rules[0].owners, ("@global",))

    def test_trailing_comment_ends_owner_list(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual(rules[3].owners, ("@root-doc",))

    def test_rule_without_owners_is_kept(self) -> None:
        rules = parse_codeowners("docs/\n")
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].owners, ())
        self.assertTrue(rules[0].valid)

    def test_escaped_hash_pattern_is_not_comment(self) -> None:
        rules = parse_codeowners("\\#notes @team\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertEqual(rules[0].owners, ("@team",))

    def test_empty_content_has_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), ())
        self.assertEqual(parse_codeowners("# only\n\n   \n"), ())

    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_codeowners(None)  # type: ignore[arg-type]


class TestOwnerValidation(unittest.TestCase):
    def test_valid_owner_forms(self) -> None:
        for token in ("@user", "@my-user", "@org/team", "dev@example.com"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_owner_forms(self) -> None:
        for token in ("user", "@-bad", "@bad-", "@@bad", "@org/", "@a" * 2 + "x" * 40, "@", ""):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_invalid_owner_reported_and_ignored_in_resolution(self) -> None:
        content = "* @global\n*.js @@bad\n"
        audit = audit_ownership(content, ["app.js"])
        self.assertEqual(audit.invalid_owners, ((2, "@@bad"),))
        self.assertEqual(audit.owners["app.js"], ("@global",))


class TestNormalizePath(unittest.TestCase):
    def test_normalizes_separators_and_dots(self) -> None:
        self.assertEqual(normalize_path("./a//b\\c.txt"), "a/b/c.txt")

    def test_rejects_malformed_paths(self) -> None:
        for bad in ("", "   ", "/abs/x", "C:/x", "../x", "a/../b", "./", 5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    normalize_path(bad)  # type: ignore[arg-type]


class TestMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build/", "src/build/x.o"))
        self.assertTrue(match_pattern("*.md", "docs/sub/b.md"))

    def test_anchored_pattern_only_matches_from_root(self) -> None:
        self.assertTrue(match_pattern("/build/", "build/x.o"))
        self.assertFalse(match_pattern("/build/", "src/build/x.o"))

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b/c.md"))
        self.assertTrue(match_pattern("docs", "docs/a.md"))
        self.assertFalse(match_pattern("docs/", "docs.md"))

    def test_single_star_does_not_cross_slash(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/b.md"))
        self.assertFalse(match_pattern("/*.md", "docs/a.md"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_pattern("file?.txt", "a/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "a/file12.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("src/**/x.py", "src/x.py"))
        self.assertTrue(match_pattern("src/**/x.py", "src/app/deep/x.py"))
        self.assertFalse(match_pattern("src/**/x.py", "lib/x.py"))
        self.assertTrue(match_pattern("docs/**", "docs/a/b.md"))
        self.assertFalse(match_pattern("docs/**", "other/a.md"))

    def test_escaped_hash_matches_literal_hash(self) -> None:
        self.assertTrue(match_pattern("\\#file", "#file"))

    def test_empty_pattern_matches_nothing(self) -> None:
        self.assertFalse(match_pattern("/", "a.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual(resolve_owners(rules, "README.md"), ("@md-user",))
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@root-doc",))
        self.assertEqual(resolve_owners(rules, "docs/sub/b.md"), ("@md-user",))
        self.assertEqual(resolve_owners(rules, "src/app/x.py"), ("dev@example.com",))
        self.assertEqual(resolve_owners(rules, "build/out.bin"), ("@global",))

    def test_later_rule_overrides_earlier_regardless_of_specificity(self) -> None:
        rules = parse_codeowners("/app.py @specific\n* @broad\n")
        self.assertEqual(resolve_owners(rules, "app.py"), ("@broad",))

    def test_no_matching_rule_returns_empty(self) -> None:
        rules = parse_codeowners("*.md @docs\n")
        self.assertEqual(resolve_owners(rules, "main.py"), ())

    def test_rule_without_owners_clears_ownership(self) -> None:
        rules = parse_codeowners("* @global\ndocs/\n")
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ())
        self.assertEqual(resolve_owners(rules, "app.py"), ("@global",))


class TestAudit(unittest.TestCase):
    def test_owned_and_unowned_partition(self) -> None:
        audit = audit_ownership("docs/ @docs\n", ["docs/a.md", "src/x.py"])
        self.assertEqual(audit.unowned, ("src/x.py",))
        self.assertEqual(audit.owners["docs/a.md"], ("@docs",))

    def test_owner_without_rule_file_is_unowned(self) -> None:
        audit = audit_ownership("", ["a.txt"])
        self.assertEqual(audit.unowned, ("a.txt",))
        self.assertEqual(audit.coverage_percent, 0.0)

    def test_per_owner_counts_and_coverage(self) -> None:
        audit = audit_ownership(SAMPLE, FILES)
        self.assertEqual(audit.files, tuple(sorted(FILES)))
        self.assertEqual(
            audit.per_owner,
            {
                "@global": 2,
                "@md-user": 2,
                "@root-doc": 1,
                "dev@example.com": 2,
            },
        )
        self.assertEqual(audit.unowned, ())
        self.assertEqual(audit.coverage_percent, 100.0)

    def test_coverage_percentage_rounded(self) -> None:
        audit = audit_ownership("a.txt @x\n", ["a.txt", "b.txt", "c.txt"])
        self.assertEqual(audit.coverage_percent, 33.33)
        self.assertEqual(audit.unowned, ("b.txt", "c.txt"))

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_ownership("* @x\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.files, ())
        self.assertEqual(audit.per_owner, {})

    def test_duplicate_and_unsorted_files_deduplicated(self) -> None:
        audit = audit_ownership("* @x\n", ["b.py", "a.py", "./b.py"])
        self.assertEqual(audit.files, ("a.py", "b.py"))

    def test_malformed_file_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_ownership("* @x\n", ["../escape.py"])

    def test_shadowed_rule_reported_as_dead(self) -> None:
        audit = audit_ownership("*.txt @a\n*.txt @b\n", ["x.txt", "y.txt"])
        self.assertEqual(audit.dead_rules, (DeadRule(1, "*.txt", "shadowed"),))
        self.assertEqual(audit.owners["x.txt"], ("@b",))

    def test_rule_matching_no_file_reported_as_dead(self) -> None:
        audit = audit_ownership("*.rs @rust\n* @x\n", ["main.py"])
        self.assertEqual(audit.dead_rules, (DeadRule(1, "*.rs", "no-match"),))

    def test_partially_shadowed_rule_is_not_dead(self) -> None:
        audit = audit_ownership("docs/ @d\ndocs/a.md @a\n", ["docs/a.md", "docs/b.md"])
        self.assertEqual(audit.dead_rules, ())
        self.assertEqual(audit.owners["docs/a.md"], ("@a",))
        self.assertEqual(audit.owners["docs/b.md"], ("@d",))

    def test_invalid_rule_is_not_reported_as_dead(self) -> None:
        audit = audit_ownership("*.py @@bad\n", ["a.py"])
        self.assertEqual(audit.dead_rules, ())
        self.assertEqual(audit.invalid_owners, ((1, "@@bad"),))
        self.assertEqual(audit.unowned, ("a.py",))


if __name__ == "__main__":
    unittest.main()
