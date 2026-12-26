import unittest

from repo_ready.codeowners_audit_d26o7b_169 import (
    audit_codeowners,
    is_valid_owner,
    match_rule,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


def matches(pattern: str, path: str) -> bool:
    return match_rule(parse_codeowners(f"{pattern} @o/t")[0], path)


class TestParseComments(unittest.TestCase):
    def test_full_line_comment_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_with_no_owner_before_it_has_no_owners(self) -> None:
        rules = parse_codeowners("*.js #@not-an-owner\n")
        self.assertEqual(rules[0].owners, ())

    def test_escaped_hash_pattern_is_a_literal_pattern(self) -> None:
        rules = parse_codeowners("\\#notes @docs\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertTrue(matches("\\#notes", "#notes"))

    def test_inline_comment_does_not_change_resolution(self) -> None:
        content = "* @global\n*.js @js-owner #This is an inline comment.\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@js-owner",))
        self.assertEqual(owners_of(content, "README.md"), ("@global",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @a\n*.py @b\n"
        self.assertEqual(owners_of(content, "x.py"), ("@b",))

    def test_later_general_rule_overrides_earlier_specific_rule(self) -> None:
        content = "/src/app.py @specific\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@everyone",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @a\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/lib.c"), ("@a",))

    def test_multiple_owners_are_all_returned(self) -> None:
        self.assertEqual(owners_of("*.md @docs @org/writers a@example.com\n", "a.md"),
                         ("@docs", "@org/writers", "a@example.com"))

    def test_rule_with_invalid_owner_is_ignored_entirely(self) -> None:
        content = "* @a\n*.py @not-valid-!\n"
        self.assertEqual(owners_of(content, "x.py"), ("@a",))

    def test_no_match_means_no_owners(self) -> None:
        self.assertEqual(owners_of("/docs/ @docs\n", "src/app.py"), ())


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(matches("*.log", "a/b/c/debug.log"))
        self.assertTrue(matches("build", "build/out.o"))
        self.assertTrue(matches("build", "src/build/out.o"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(matches("/build", "build/out.o"))
        self.assertFalse(matches("/build", "src/build/out.o"))

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertTrue(matches("docs/guide.md", "docs/guide.md"))
        self.assertFalse(matches("docs/guide.md", "x/docs/guide.md"))

    def test_trailing_slash_directory_matches_only_directories(self) -> None:
        self.assertTrue(matches("logs/", "logs/app/today.txt"))
        self.assertFalse(matches("logs/", "logs"))  # a file named logs
        self.assertTrue(matches("logs/", "a/logs/x.txt"))

    def test_anchored_directory_only_at_root(self) -> None:
        self.assertTrue(matches("/logs/", "logs/x.txt"))
        self.assertFalse(matches("/logs/", "a/logs/x.txt"))

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertFalse(matches("/doc", "docs/a.md"))
        self.assertTrue(matches("/doc", "doc/a.md"))

    def test_single_star_does_not_cross_slash(self) -> None:
        self.assertTrue(matches("/docs/*", "docs/a.md"))
        self.assertFalse(matches("/docs/*", "docs/deep/a.md"))

    def test_question_mark_matches_one_non_slash_char(self) -> None:
        self.assertTrue(matches("/file?.txt", "file1.txt"))
        self.assertFalse(matches("/file?.txt", "file/.txt"))
        self.assertFalse(matches("/file?.txt", "file12.txt"))

    def test_double_star_forms(self) -> None:
        self.assertTrue(matches("**/logs", "logs"))
        self.assertTrue(matches("**/logs", "a/b/logs/x"))
        self.assertTrue(matches("/a/**/z.txt", "a/z.txt"))
        self.assertTrue(matches("/a/**/z.txt", "a/b/c/z.txt"))
        self.assertTrue(matches("/apps/**", "apps/x/y.ts"))
        self.assertFalse(matches("/apps/**", "apps"))

    def test_glob_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(matches("/a+b.txt", "a+b.txt"))
        self.assertFalse(matches("/a+b.txt", "aab.txt"))


class TestValidOwner(unittest.TestCase):
    def test_accepts_user_team_and_email(self) -> None:
        for token in ("@octocat", "@my-org/team_1", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)

    def test_rejects_malformed_handles(self) -> None:
        for token in ("@-bad", "@bad-", "@double--dash", "@", "@org/", "plain", "@a b"):
            self.assertFalse(is_valid_owner(token), token)

    def test_rejects_overlong_username(self) -> None:
        self.assertTrue(is_valid_owner("@" + "a" * 39))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestAudit(unittest.TestCase):
    def test_invalid_owner_is_reported_with_line(self) -> None:
        report = audit_codeowners("# c\n*.py @ok\n*.md @bad!handle\n", ["a.py", "b.md"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(3, "invalid-owner")])

    def test_shadowed_dead_rule_is_reported(self) -> None:
        content = "/src/*.py @first\n/src/*.py @second\n"
        report = audit_codeowners(content, ["src/a.py", "src/b.py"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", report.issues[0].message)

    def test_rule_that_wins_some_file_is_not_shadowed(self) -> None:
        content = "*.py @first\n/src/*.py @second\n"
        report = audit_codeowners(content, ["a.py", "src/b.py"])
        self.assertEqual(report.issues, ())

    def test_unmatched_dead_rule_is_reported(self) -> None:
        report = audit_codeowners("/gone/ @x\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(1, "unmatched")])

    def test_rule_with_invalid_owner_is_not_also_reported_as_dead(self) -> None:
        report = audit_codeowners("*.py @bad!\n", ["a.py"])
        self.assertEqual([i.kind for i in report.issues], ["invalid-owner"])

    def test_unowned_files_are_listed(self) -> None:
        report = audit_codeowners("/src/ @core\n", ["src/a.py", "docs/b.md"])
        self.assertEqual(report.unowned, ("docs/b.md",))
        self.assertEqual(report.owned, ("src/a.py",))
        self.assertFalse(report.ok)

    def test_owners_by_file_is_sorted_and_deduplicated(self) -> None:
        report = audit_codeowners("* @a\n", ["b.py", "a.py", "a.py", "./c.py"])
        self.assertEqual(report.files, ("a.py", "b.py", "c.py"))

    def test_unowned_file_when_clearing_rule_wins(self) -> None:
        report = audit_codeowners("* @a\n/vendor/\n", ["vendor/x.c", "main.c"])
        self.assertEqual(report.owners_by_file["vendor/x.c"], ())
        self.assertEqual(report.owners_by_file["main.c"], ("@a",))

    def test_per_owner_counts_are_sorted_and_count_each_co_owner(self) -> None:
        content = "* @zed\n/src/ @amy @zed\n"
        report = audit_codeowners(content, ["src/a.py", "src/b.py", "README.md"])
        self.assertEqual(report.owner_counts, {"@amy": 2, "@zed": 3})
        self.assertEqual(list(report.owner_counts), ["@amy", "@zed"])

    def test_coverage_percentage(self) -> None:
        report = audit_codeowners("/src/ @core\n", ["src/a", "src/b", "c", "d"])
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_is_rounded_deterministically(self) -> None:
        report = audit_codeowners("/a/ @x\n", ["a/1", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_tracked_list_is_fully_covered(self) -> None:
        report = audit_codeowners("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})

    def test_audit_is_deterministic_for_same_input(self) -> None:
        content = "* @a\n/src/ @b\n*.md @c\n"
        files = ["src/x.py", "a.md", "z/q.txt"]
        self.assertEqual(audit_codeowners(content, files), audit_codeowners(content, reversed(files)))

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("/etc/passwd")
        with self.assertRaises(ValueError):
            normalize_path("../outside.txt")
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["../x"])

    def test_backslash_paths_are_normalized(self) -> None:
        self.assertEqual(normalize_path("src\\app.py"), "src/app.py")


if __name__ == "__main__":
    unittest.main()
