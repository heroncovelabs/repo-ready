import unittest

from repo_ready.codeowners_audit_d26o8a_197 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    owners_for_path,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_skipped_with_line_numbers(self) -> None:
        rules = parse_codeowners("# header\n\n/docs/ @a\n*.py @org/team # trailing\n")
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "/docs/", ("@a",)),
                CodeownersRule(4, "*.py", ("@org/team",)),
            ),
        )

    def test_pattern_without_owners_has_empty_owner_tuple(self) -> None:
        rules = parse_codeowners("*.md\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.md", ()),))

    def test_escaped_hash_pattern_is_kept(self) -> None:
        rules = parse_codeowners("\\#notes @a\n")
        self.assertEqual(rules[0].pattern, "\\#notes")

    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_codeowners(None)  # type: ignore[arg-type]


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.py", "src/a/b.py"))
        self.assertTrue(match_pattern("docs/", "x/docs/a.md"))
        self.assertFalse(match_pattern("*.py", "src/a/b.txt"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/docs/", "docs/a.md"))
        self.assertFalse(match_pattern("/docs/", "x/docs/a.md"))
        self.assertTrue(match_pattern("src/*.py", "src/m.py"))
        self.assertFalse(match_pattern("src/*.py", "other/src/m.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(match_pattern("/src/*.py", "src/pkg/m.py"))
        self.assertTrue(match_pattern("/src/**/m.py", "src/pkg/m.py"))

    def test_final_star_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))

    def test_trailing_double_star_matches_everything_below(self) -> None:
        self.assertTrue(match_pattern("doc/**", "doc/x/y.md"))
        self.assertFalse(match_pattern("doc/**", "doc"))

    def test_directory_pattern_owns_nested_files(self) -> None:
        self.assertTrue(match_pattern("/lib/", "lib/deep/x.py"))

    def test_question_mark_matches_one_non_slash_char(self) -> None:
        self.assertTrue(match_pattern("/a?.txt", "ab.txt"))
        self.assertFalse(match_pattern("/a?.txt", "a/.txt"))

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            owners_for_path((), "")


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @a\n*.py @b\n/src/ @c\n")
        self.assertEqual(owners_for_path(rules, "src/x.py"), ("@c",))
        self.assertEqual(owners_for_path(rules, "lib/x.py"), ("@b",))
        self.assertEqual(owners_for_path(rules, "README"), ("@a",))

    def test_matching_rule_with_no_owners_makes_path_unowned(self) -> None:
        rules = parse_codeowners("* @a\n/vendor/\n")
        self.assertEqual(owners_for_path(rules, "vendor/lib.py"), ())
        self.assertEqual(owners_for_path(rules, "app.py"), ("@a",))

    def test_invalid_rule_is_skipped_when_resolving(self) -> None:
        rules = parse_codeowners("*.py @a\n*.py not-an-owner\n")
        self.assertEqual(owners_for_path(rules, "a.py"), ("@a",))

    def test_no_match_returns_empty(self) -> None:
        rules = parse_codeowners("/only/ @a\n")
        self.assertEqual(owners_for_path(rules, "other.py"), ())


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@user", "@a-b", "@org/team", "@org/team.x", "dev@example.com"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_handles(self) -> None:
        for token in ("@", "@-x", "@a--b", "@bad_user", "@org/", "plain", "a@b"):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_overlong_username_invalid(self) -> None:
        self.assertTrue(is_valid_owner("@" + "a" * 39))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_codeowners("*.py @a\n*.md\n", ["a.py", "b.txt", "c.md"])
        self.assertEqual(report.unowned, ("b.txt", "c.md"))
        self.assertEqual(report.owners_by_path["a.py"], ("@a",))
        self.assertEqual(report.coverage, 100.0 / 3)
        self.assertFalse(report.ok)

    def test_fully_covered_is_ok(self) -> None:
        report = audit_codeowners("* @a\n", ["a.py", "dir/b.md"])
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.coverage, 100.0)
        self.assertTrue(report.ok)

    def test_per_owner_counts_sorted(self) -> None:
        report = audit_codeowners("*.py @x @y\n*.md @y\n", ["a.py", "b.py", "c.md"])
        self.assertEqual(report.owned_counts, (("@y", 3), ("@x", 2)))

    def test_paths_are_deduplicated(self) -> None:
        report = audit_codeowners("* @a\n", ["a.py", "a.py", "/a.py"])
        self.assertEqual(report.owners_by_path, {"a.py": ("@a",)})
        self.assertEqual(report.coverage, 100.0)

    def test_empty_tracked_list_is_full_coverage(self) -> None:
        report = audit_codeowners("* @a\n", [])
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.coverage, 100.0)
        self.assertTrue(report.ok)

    def test_shadowed_dead_rules_reported(self) -> None:
        content = "*.py @a\n/src/*.py @b\n*.py @c\n"
        report = audit_codeowners(content, ["src/x.py"])
        self.assertEqual(report.shadowed_lines, (1, 2))
        self.assertEqual(report.owners_by_path["src/x.py"], ("@c",))

    def test_rule_with_no_matches_is_not_shadowed(self) -> None:
        report = audit_codeowners("/nothing/ @a\n", ["a.py"])
        self.assertEqual(report.shadowed_lines, ())

    def test_invalid_owner_reported_and_rule_not_shadow_checked(self) -> None:
        report = audit_codeowners("*.py @a\n*.py not-an-owner\n", ["a.py"])
        self.assertEqual(report.invalid_owners, ((2, "not-an-owner"),))
        self.assertEqual(report.shadowed_lines, ())
        self.assertEqual(report.owners_by_path["a.py"], ("@a",))
        self.assertFalse(report.ok)


if __name__ == "__main__":
    unittest.main()
