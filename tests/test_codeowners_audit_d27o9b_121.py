import unittest

from repo_ready.codeowners_audit_d27o9b_121 import (
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owner,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py-team  # trailing\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_empty_content_has_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), ())
        self.assertEqual(parse_codeowners("# only a comment\n   \n"), ())

    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_codeowners(None)  # type: ignore[arg-type]

    def test_invalid_owner_tokens_are_kept_verbatim(self) -> None:
        rule = parse_codeowners("*.md @docs not-an-owner\n")[0]
        self.assertEqual(rule.owners, ("@docs", "not-an-owner"))
        self.assertEqual(rule.invalid_owners, ("not-an-owner",))
        self.assertFalse(rule.is_valid)


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@octocat", "@org/team-a", "dev@example.com", "@a"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_handles(self) -> None:
        for token in ("octocat", "@-bad", "@bad-", "@org/", "x@y", "@"):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_username_length_boundary(self) -> None:
        self.assertTrue(is_valid_owner("@" + "a" * 39))
        self.assertFalse(is_valid_owner("@" + "a" * 40))

    def test_non_string_is_invalid(self) -> None:
        self.assertFalse(is_valid_owner(None))  # type: ignore[arg-type]


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "app.js"))
        self.assertTrue(match_pattern("*.js", "web/src/app.js"))
        self.assertFalse(match_pattern("*.js", "app.ts"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("/docs/*", "src/docs/a.md"))
        self.assertTrue(match_pattern("src/app.py", "src/app.py"))
        self.assertFalse(match_pattern("src/app.py", "other/src/app.py"))

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("/web/", "web/a/b.js"))
        self.assertTrue(match_pattern("web/", "web/a.js"))
        self.assertTrue(match_pattern("docs", "docs/x/y.md"))
        self.assertFalse(match_pattern("/web/", "webs/a.js"))

    def test_trailing_star_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("/docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("/docs/*", "docs/deep/a.md"))
        self.assertFalse(match_pattern("/docs/*", "docs"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "logs"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(match_pattern("apps/**", "apps/x/y/z.py"))
        self.assertTrue(match_pattern("a/**/b.txt", "a/b.txt"))
        self.assertTrue(match_pattern("a/**/b.txt", "a/x/y/b.txt"))

    def test_question_mark_and_star_do_not_cross_slash(self) -> None:
        self.assertTrue(match_pattern("/a?c.py", "abc.py"))
        self.assertFalse(match_pattern("/a?c.py", "a/c.py"))
        self.assertFalse(match_pattern("/*.py", "pkg/mod.py"))

    def test_escaped_hash_is_literal(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))
        self.assertTrue(match_pattern("\\#notes", "a/#notes"))

    def test_leading_dot_slash_on_path_is_normalised(self) -> None:
        self.assertTrue(match_pattern("/src/", "./src/a.py"))

    def test_empty_pattern_rejected(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    match_pattern(bad, "a.py")

    def test_empty_path_rejected(self) -> None:
        for bad in ("", "/", "./"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    match_pattern("*.py", bad)

    def test_root_slash_pattern_matches_nothing(self) -> None:
        self.assertFalse(match_pattern("/", "a.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.js @js\n/web/ @web\n")
        self.assertEqual(resolve_owner(rules, "README.md"), ("@default",))
        self.assertEqual(resolve_owner(rules, "lib/app.js"), ("@js",))
        self.assertEqual(resolve_owner(rules, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        rules = parse_codeowners("/web/ @web\n* @default\n")
        self.assertEqual(resolve_owner(rules, "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        rules = parse_codeowners("* @default\n/vendor/\n")
        self.assertEqual(resolve_owner(rules, "vendor/lib.c"), ())
        self.assertEqual(resolve_owner(rules, "src/main.c"), ("@default",))

    def test_invalid_rule_is_ignored_when_resolving(self) -> None:
        rules = parse_codeowners("* @default\n*.md @docs not-an-owner\n")
        self.assertEqual(resolve_owner(rules, "README.md"), ("@default",))

    def test_no_match_returns_empty(self) -> None:
        rules = parse_codeowners("*.py @py\n")
        self.assertEqual(resolve_owner(rules, "main.go"), ())

    def test_resolve_rejects_empty_path(self) -> None:
        rules = parse_codeowners("* @default\n")
        with self.assertRaises(ValueError):
            resolve_owner(rules, "")


class TestCoverageAudit(unittest.TestCase):
    def test_counts_owners_and_percentage(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web @js\n"
        files = ["README.md", "lib/app.js", "web/app.js", "web/index.html", "lib/x.js"]
        report = audit_coverage(content, files)
        self.assertEqual(report.total_files, 5)
        self.assertEqual(
            report.owned_files,
            ("README.md", "lib/app.js", "lib/x.js", "web/app.js", "web/index.html"),
        )
        self.assertEqual(report.unowned_files, ())
        self.assertEqual(report.owners, {"@default": 1, "@js": 4, "@web": 2})
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, ())
        self.assertTrue(report.ok)

    def test_unowned_files_detected(self) -> None:
        content = "/src/ @src\n"
        report = audit_coverage(content, ["src/a.py", "docs/readme.md", "top.txt"])
        self.assertEqual(report.owned_files, ("src/a.py",))
        self.assertEqual(report.unowned_files, ("docs/readme.md", "top.txt"))
        self.assertEqual(report.owners, {"@src": 1})
        self.assertAlmostEqual(report.coverage_percent, 33.33)
        self.assertFalse(report.ok)

    def test_ownerless_rule_leaves_files_unowned(self) -> None:
        content = "* @default\n/vendor/\n"
        report = audit_coverage(content, ["vendor/lib.c", "src/main.c"])
        self.assertEqual(report.unowned_files, ("vendor/lib.c",))
        self.assertEqual(report.owners, {"@default": 1})
        self.assertEqual(report.coverage_percent, 50.0)

    def test_dead_rule_detected(self) -> None:
        content = "/docs/ @docs\n* @all\n"
        report = audit_coverage(content, ["docs/a.md", "src/b.py"])
        self.assertEqual(report.dead_rules, (1,))
        self.assertEqual(report.owners, {"@all": 2})
        self.assertFalse(report.ok)

    def test_rule_matching_nothing_is_not_dead(self) -> None:
        content = "/missing/ @ghost\n* @all\n"
        report = audit_coverage(content, ["a.py"])
        self.assertEqual(report.dead_rules, ())
        self.assertTrue(report.ok)

    def test_invalid_owner_reported_and_rule_ignored(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        report = audit_coverage(content, ["README.md"])
        self.assertEqual(report.invalid_owners, {2: ("not-an-owner",)})
        self.assertEqual(report.owned_files, ("README.md",))
        self.assertEqual(report.owners, {"@default": 1})
        self.assertFalse(report.ok)

    def test_invalid_rule_is_not_reported_as_dead(self) -> None:
        content = "* @default\n*.md not-an-owner\n"
        report = audit_coverage(content, ["README.md"])
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.invalid_owners, {2: ("not-an-owner",)})

    def test_duplicate_paths_counted_once_and_sorted(self) -> None:
        content = "* @a\n"
        report = audit_coverage(content, ["./b.py", "a.py", "b.py", "/a.py"])
        self.assertEqual(report.total_files, 2)
        self.assertEqual(report.owned_files, ("a.py", "b.py"))
        self.assertEqual(report.owners, {"@a": 2})

    def test_empty_file_list_is_full_coverage(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.total_files, 0)
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owners, {})
        self.assertEqual(report.dead_rules, ())

    def test_empty_content_leaves_everything_unowned(self) -> None:
        report = audit_coverage("", ["a.py"])
        self.assertEqual(report.unowned_files, ("a.py",))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertFalse(report.ok)

    def test_owner_counts_are_sorted(self) -> None:
        report = audit_coverage("* @zeta @alpha\n", ["x"])
        self.assertEqual(list(report.owners), ["@alpha", "@zeta"])

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage(None, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", ["a.py", ""])
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", [None])  # type: ignore[list-item]


class TestEdgeCases(unittest.TestCase):
    def test_identical_later_rule_shadows_earlier_one(self) -> None:
        content = "/src/ @first\n/src/ @second\n"
        report = audit_coverage(content, ["src/a.py"])
        self.assertEqual(report.dead_rules, (1,))
        self.assertEqual(report.owners, {"@second": 1})

    def test_overlapping_rules_last_one_wins_for_shared_file(self) -> None:
        content = "* @broad\n/src/ @src\n"
        report = audit_coverage(content, ["src/a.py", "other.py"])
        self.assertEqual(report.owners, {"@broad": 1, "@src": 1})
        self.assertEqual(report.dead_rules, ())

    def test_first_and_last_file_both_owned(self) -> None:
        content = "/a/ @a\n/z/ @z\n"
        report = audit_coverage(content, ["a/1", "z/9"])
        self.assertEqual(report.owned_files, ("a/1", "z/9"))
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, ())

    def test_ownerless_later_rule_clears_earlier_owner(self) -> None:
        content = "* @default\n/src/\n"
        report = audit_coverage(content, ["src/a.py", "b.py"])
        self.assertEqual(report.unowned_files, ("src/a.py",))
        self.assertEqual(report.owners, {"@default": 1})
        self.assertEqual(report.dead_rules, ())

    def test_resolve_after_failed_empty_path_still_works(self) -> None:
        rules = parse_codeowners("* @default\n")
        with self.assertRaises(ValueError):
            resolve_owner(rules, "")
        self.assertEqual(resolve_owner(rules, "a.py"), ("@default",))
