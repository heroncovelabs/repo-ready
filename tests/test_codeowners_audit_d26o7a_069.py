import unittest

from repo_ready.codeowners_audit_d26o7a_069 import (
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


def kinds(report) -> list[str]:
    return [issue.kind for issue in report.issues]


class ParseCommentTests(unittest.TestCase):
    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_token_before_owner_ends_the_owner_list(self) -> None:
        rules = parse_codeowners("*.md #docs @team\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(owners_of("*.md #docs @team\n", "README.md"), ())

    def test_hash_glued_to_owner_starts_comment(self) -> None:
        rules = parse_codeowners("*.py @py-team#note @other\n")
        self.assertEqual(rules[0].owners, ("@py-team",))

    def test_full_line_comment_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   # indented\n*.py @a\n")
        self.assertEqual([r.line for r in rules], [4])

    def test_escaped_hash_pattern_is_a_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_rule_line_numbers_are_one_based(self) -> None:
        rules = parse_codeowners("\n# c\n*.py @a\n")
        self.assertEqual(rules[0].line, 3)


class PrecedenceTests(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @global\n*.py @python\nsrc/app.py @app\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@app",))
        self.assertEqual(owners_of(content, "lib/util.py"), ("@python",))
        self.assertEqual(owners_of(content, "README.md"), ("@global",))

    def test_later_rule_without_owners_unowns_the_path(self) -> None:
        content = "*.py @python\n/vendor/*.py\n"
        self.assertEqual(owners_of(content, "vendor/x.py"), ())
        self.assertEqual(owners_of(content, "app/x.py"), ("@python",))

    def test_rule_with_invalid_owner_is_ignored_when_resolving(self) -> None:
        content = "*.py @python\n*.py @bad_name!\n"
        self.assertEqual(owners_of(content, "a.py"), ("@python",))


class AnchoringTests(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("*.log @ops\n", "a/b/c.log"), ("@ops",))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("/build @ops\n", "build"), ("@ops",))
        self.assertEqual(owners_of("/build @ops\n", "pkg/build"), ())

    def test_internal_slash_anchors_to_root(self) -> None:
        content = "src/app.py @app\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@app",))
        self.assertEqual(owners_of(content, "vendor/src/app.py"), ())

    def test_trailing_slash_only_is_unanchored_directory(self) -> None:
        self.assertEqual(owners_of("docs/ @docs\n", "a/docs/x.md"), ("@docs",))

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        self.assertEqual(owners_of("src/ @s\n", "src/a/b/c.py"), ("@s",))

    def test_directory_only_pattern_does_not_match_plain_file(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build"), ())

    def test_star_final_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @d\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@d",))
        self.assertEqual(owners_of(content, "docs/a/deep.md"), ())


class GlobTests(unittest.TestCase):
    def test_star_does_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("/*.js @j\n", "x/y.js"), ())
        self.assertEqual(owners_of("/*.js @j\n", "y.js"), ("@j",))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertEqual(owners_of("file?.txt @f\n", "a/file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "a/file12.txt"), ())

    def test_double_star_prefix_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/logs/ @ops\n", "logs/x"), ("@ops",))
        self.assertEqual(owners_of("**/logs/ @ops\n", "a/b/logs/x"), ("@ops",))

    def test_double_star_suffix_matches_everything_beneath(self) -> None:
        self.assertEqual(owners_of("/docs/** @d\n", "docs/a/b.md"), ("@d",))
        self.assertEqual(owners_of("/docs/** @d\n", "docs"), ())


class ValidOwnerTests(unittest.TestCase):
    def test_accepts_user_team_and_email(self) -> None:
        for token in ("@octocat", "@org/team-x", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)

    def test_rejects_malformed_handles(self) -> None:
        for token in ("@", "@-bad", "@bad-", "@a_b", "@org/", "nobody", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(token), token)

    def test_audit_reports_invalid_owner_line(self) -> None:
        report = audit_codeowners("*.py @bad_name!\n", ["a.py"])
        self.assertEqual(kinds(report), ["invalid-owner"])
        self.assertEqual(report.issues[0].line, 1)


class AuditTests(unittest.TestCase):
    def test_shadowed_dead_rule_is_reported_with_overriding_line(self) -> None:
        content = "*.py @early\n*.py @late\n"
        report = audit_codeowners(content, ["a.py", "pkg/b.py"])
        self.assertEqual(kinds(report), ["shadowed"])
        self.assertEqual(report.issues[0].line, 1)
        self.assertIn("line(s) 2", report.issues[0].message)

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        content = "*.py @early\nsrc/a.py @late\n"
        report = audit_codeowners(content, ["a.py", "src/a.py"])
        self.assertEqual(kinds(report), [])

    def test_rule_matching_no_tracked_path_is_unmatched(self) -> None:
        report = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(kinds(report), ["unmatched"])

    def test_unowned_files_are_listed(self) -> None:
        content = "/src/ @src\n"
        report = audit_codeowners(content, ["src/a.py", "README.md", "docs/x.md"])
        self.assertEqual(report.owned, ("src/a.py",))
        self.assertEqual(report.unowned, ("README.md", "docs/x.md"))
        self.assertFalse(report.ok)

    def test_owner_counts_are_sorted_and_count_multi_owner_files(self) -> None:
        content = "* @zed\n*.py @bob @alice\n"
        report = audit_codeowners(content, ["b.py", "a.py", "c.md"])
        self.assertEqual(report.owner_counts, (("@alice", 2), ("@bob", 2), ("@zed", 1)))
        self.assertEqual(report.effective["a.py"], ("@alice", "@bob"))

    def test_owner_counts_are_deterministic_across_input_order(self) -> None:
        content = "* @a\n*.py @b\n"
        first = audit_codeowners(content, ["x.py", "y.md", "z.py"])
        second = audit_codeowners(content, ["z.py", "y.md", "x.py", "x.py"])
        self.assertEqual(first.owner_counts, second.owner_counts)
        self.assertEqual(first.owned, second.owned)

    def test_coverage_percentage(self) -> None:
        report = audit_codeowners("*.py @p\n", ["a.py", "b.py", "c.md"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_coverage_is_full_for_no_files(self) -> None:
        report = audit_codeowners("*.py @p\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.total, 0)

    def test_unowned_paths_are_detected_when_no_rule_matches(self) -> None:
        report = audit_codeowners("", ["a.py"])
        self.assertEqual(report.unowned, ("a.py",))
        self.assertEqual(report.coverage_percent, 0.0)

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        report = audit_codeowners("*.py @p\n", ["./a.py", "a.py", "dir\\b.py"])
        self.assertEqual(report.owned, ("a.py", "dir/b.py"))

    def test_absolute_and_escaping_paths_are_rejected(self) -> None:
        for bad in ("/etc/passwd", "../x", "a/../../x", ""):
            with self.assertRaises(ValueError, msg=bad):
                normalize_path(bad)


if __name__ == "__main__":
    unittest.main()
