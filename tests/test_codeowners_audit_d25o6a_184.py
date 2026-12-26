import unittest

from repo_ready.codeowners_audit_d25o6a_184 import (
    audit_coverage,
    effective_owners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(text), path)


class TestParseComments(unittest.TestCase):
    def test_full_line_comment_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_yields_no_owner_token(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_after_pattern_only_has_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())

    def test_hash_inside_word_is_not_a_comment(self) -> None:
        rules = parse_codeowners("*.js @a#b\n")
        self.assertEqual(rules[0].owners, ("@a#b",))

    def test_escaped_hash_pattern_is_a_pattern(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        text = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(text, "README.md"), ("@default",))
        self.assertEqual(owners_of(text, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(text, "web/app.js"), ("@web",))

    def test_earlier_rule_never_overrides_later_one(self) -> None:
        text = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(text, "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        text = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(text, "vendor/lib.c"), ())
        self.assertEqual(owners_of(text, "src/main.c"), ("@default",))

    def test_rule_with_invalid_owner_is_ignored_for_resolution(self) -> None:
        text = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(text, "README.md"), ("@default",))

    def test_no_matching_rule_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("apps/ @apps\n", "nested/apps/x.py"), ("@apps",))

    def test_leading_slash_anchors_to_root(self) -> None:
        text = "/docs/ @docs\n"
        self.assertEqual(owners_of(text, "docs/a/b.md"), ("@docs",))
        self.assertEqual(owners_of(text, "src/docs/b.md"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        text = "build/logs @logs\n"
        self.assertEqual(owners_of(text, "build/logs/x.log"), ("@logs",))
        self.assertEqual(owners_of(text, "src/build/logs/x.log"), ())

    def test_unanchored_name_without_slash_matches_directory_and_file(self) -> None:
        self.assertEqual(owners_of("docs @d\n", "a/docs/x.md"), ("@d",))
        self.assertEqual(owners_of("docs @d\n", "docs"), ("@d",))

    def test_directory_pattern_does_not_own_same_named_file(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build"), ())

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())
        self.assertEqual(owners_of("/doc @d\n", "doc/a.md"), ("@d",))


class TestGlobs(unittest.TestCase):
    def test_extension_glob(self) -> None:
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.js"), ("@js",))
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.jsx"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        text = "docs/* @docs\n"
        self.assertEqual(owners_of(text, "docs/start.md"), ("@docs",))
        self.assertEqual(owners_of(text, "docs/build/trouble.md"), ())

    def test_question_mark_matches_one_non_slash_char(self) -> None:
        self.assertEqual(owners_of("/v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("/v?.txt @v\n", "v10.txt"), ())

    def test_leading_double_star_matches_any_depth(self) -> None:
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("**/logs @l\n", "catalogs/a"), ())

    def test_trailing_double_star_matches_everything_inside(self) -> None:
        self.assertEqual(owners_of("/src/** @s\n", "src/a/b.py"), ("@s",))
        self.assertEqual(owners_of("/src/** @s\n", "lib/src/b.py"), ())

    def test_middle_double_star_matches_zero_or_more_directories(self) -> None:
        self.assertEqual(owners_of("a/**/b.txt @b\n", "a/b.txt"), ("@b",))
        self.assertEqual(owners_of("a/**/b.txt @b\n", "a/x/y/b.txt"), ("@b",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@octocat", "@a-b1", "@org/team-name", "dev+ci@example.co.uk"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_handles(self) -> None:
        for token in ("octocat", "@", "@-lead", "@dou--ble", "@org/", "@org/a/b", "user@host"):
            self.assertFalse(is_valid_owner(token), token)

    def test_audit_reports_invalid_owner_line(self) -> None:
        report = audit_coverage("* @ok\n*.md @docs bad\n", ["a.md"])
        kinds = [(i.line, i.kind) for i in report.issues]
        self.assertEqual(kinds, [(2, "invalid-owner")])
        self.assertIn("bad", report.issues[0].message)

    def test_comment_after_owner_is_not_reported_as_invalid(self) -> None:
        report = audit_coverage("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(report.issues, ())
        self.assertEqual(report.owners, (("@js-owner", 1),))


class TestDeadRules(unittest.TestCase):
    def test_rule_overridden_for_every_match_is_shadowed(self) -> None:
        report = audit_coverage("*.py @py\n* @all\n", ["a.py", "b.py"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", report.issues[0].message)

    def test_rule_winning_for_some_file_is_not_dead(self) -> None:
        report = audit_coverage("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual(report.issues, ())

    def test_duplicate_rule_is_shadowed_by_later_one(self) -> None:
        report = audit_coverage("/a/ @x\n/a/ @y\n", ["a/f"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(1, "shadowed")])

    def test_rule_matching_no_tracked_file_is_not_reported(self) -> None:
        report = audit_coverage("/nothing/ @x\n", ["a.py"])
        self.assertEqual(report.issues, ())


class TestUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_are_listed_sorted(self) -> None:
        report = audit_coverage("*.py @py\n/vendor/\n", ["b.md", "vendor/c.py", "a.py"])
        self.assertEqual(report.owned, ("a.py",))
        self.assertEqual(report.unowned, ("b.md", "vendor/c.py"))
        self.assertFalse(report.ok)

    def test_per_owner_counts_are_deterministic(self) -> None:
        text = "* @zed\n*.py @amy @org/team\n"
        paths = ["z.txt", "b.py", "a.py", "a.py", "./c.py"]
        report = audit_coverage(text, paths)
        self.assertEqual(report.total, 4)
        self.assertEqual(
            report.owners, (("@amy", 3), ("@org/team", 3), ("@zed", 1))
        )
        self.assertEqual(report, audit_coverage(text, list(reversed(paths))))

    def test_coverage_percentage(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "b.py", "c.md"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_full_coverage_is_ok(self) -> None:
        report = audit_coverage("* @all\n", ["a", "b/c"])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertTrue(report.ok)

    def test_no_tracked_files_is_full_coverage(self) -> None:
        report = audit_coverage("", [])
        self.assertEqual((report.total, report.coverage_percent), (0, 100.0))

    def test_invalid_rule_grants_no_coverage(self) -> None:
        self.assertEqual(audit_coverage("* nobody\n", ["a"]).coverage_percent, 0.0)

    def test_normalize_path_rejects_escapes_and_absolutes(self) -> None:
        self.assertEqual(normalize_path("./a\\b.py"), "a/b.py")
        with self.assertRaises(ValueError):
            normalize_path("../x")
        with self.assertRaises(ValueError):
            normalize_path("/etc/passwd")


if __name__ == "__main__":
    unittest.main()
