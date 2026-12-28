import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27n2_147 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParseComments(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# leading comment\n\n*.py @py-team  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py-team",)),
                CodeownersRule(4, "docs/", ("@org/docs", "dev@example.com")),
                CodeownersRule(5, "\\#notes", ("@me",)),
                CodeownersRule(6, "/empty", ()),
            ),
        )

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_after_pattern_without_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js #no owner here @late-owner\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_does_not_report_invalid_owner_in_audit(self) -> None:
        audit = audit_codeowners("*.js @js-owner #bad-token! not-an-owner\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestDuplicateOwners(unittest.TestCase):
    def test_duplicate_owner_is_kept_once_in_rule(self) -> None:
        rules = parse_codeowners("* @a @a\n")
        self.assertEqual(rules, (CodeownersRule(1, "*", ("@a",)),))

    def test_duplicate_owner_counts_each_file_once(self) -> None:
        audit = audit_codeowners("* @a @a\n", ["x.py", "y/z.py"])
        self.assertEqual(audit.owner_file_counts, {"@a": 2})

    def test_duplicate_invalid_owner_reported_once(self) -> None:
        audit = audit_codeowners("* bad bad\n", ["x"])
        self.assertEqual(len(audit.issues), 1)
        self.assertEqual(audit.issues[0].message, "*: invalid owner(s) bad")


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_invalid_owner_line_is_skipped_for_resolution(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_match_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestAnchoredVersusUnanchored(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("apps/ @apps\n", "nested/apps/x/y.py"), ("@apps",))

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/a/b.md"), ("@docs",))
        self.assertEqual(owners_of(content, "src/docs/b.md"), ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        content = "build/logs @logs\n"
        self.assertEqual(owners_of(content, "build/logs/x.log"), ("@logs",))
        self.assertEqual(owners_of(content, "src/build/logs/x.log"), ())

    def test_unanchored_extension_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.js"), ("@js",))
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.jsx"), ())

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())
        self.assertEqual(owners_of("/doc @d\n", "doc/a.md"), ("@d",))


class TestGlobs(unittest.TestCase):
    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/start.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/build/trouble.md"), ())

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        content = "/v?.txt @v\n"
        self.assertEqual(owners_of(content, "v1.txt"), ("@v",))
        self.assertEqual(owners_of(content, "v10.txt"), ())

    def test_leading_double_star_matches_any_depth(self) -> None:
        content = "**/logs @logs\n"
        for path in ("logs/a", "build/logs/a", "deeply/nested/logs/x/y"):
            self.assertEqual(owners_of(content, path), ("@logs",), path)
        self.assertEqual(owners_of(content, "catalogs/a"), ())

    def test_trailing_double_star_matches_everything_inside(self) -> None:
        content = "/src/** @src\n"
        self.assertEqual(owners_of(content, "src/a/b/c.py"), ("@src",))
        self.assertEqual(owners_of(content, "lib/src/c.py"), ())

    def test_middle_double_star_matches_zero_or_more_directories(self) -> None:
        content = "a/**/b.txt @b\n"
        self.assertEqual(owners_of(content, "a/b.txt"), ("@b",))
        self.assertEqual(owners_of(content, "a/x/y/b.txt"), ("@b",))


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_shadowed(self) -> None:
        audit = audit_codeowners("*.py @py\n* @all\n", ["a.py", "b.py"])
        self.assertEqual(len(audit.issues), 1)
        self.assertEqual((audit.issues[0].line, audit.issues[0].kind), (1, "shadowed"))

    def test_partially_overridden_rule_is_not_shadowed(self) -> None:
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual(audit.issues, ())

    def test_rule_matching_no_files_is_not_reported(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_directory_shadowed_by_more_specific_rule(self) -> None:
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/gen/b.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_invalid_owner_rule_is_not_reported_as_shadowed(self) -> None:
        audit = audit_codeowners("*.py @py\n* bad\n", ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])


class TestUnownedFiles(unittest.TestCase):
    def test_files_without_matching_rule_are_unowned(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.go"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("b.go",))

    def test_files_under_ownerless_rule_are_unowned(self) -> None:
        audit = audit_codeowners("* @default\n/vendor/\n", ["vendor/x.c", "src/m.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertFalse(audit.ok)

    def test_ok_when_everything_owned_and_no_issues(self) -> None:
        self.assertTrue(audit_codeowners("* @a\n", ["x"]).ok)


class TestOwnerHandles(unittest.TestCase):
    def test_valid_owners(self) -> None:
        for token in (
            "@octocat",
            "@a-b1",
            "@org/team-name",
            "@org/team_x.y",
            "dev+ci@example.co.uk",
        ):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_owners(self) -> None:
        for token in (
            "octocat",
            "@",
            "@-lead",
            "@trail-",
            "@dou--ble",
            "@org/",
            "@org/team/extra",
            "@" + "a" * 40,
            "user@",
            "user@host",
            "@user@example.com",
        ):
            self.assertFalse(is_valid_owner(token), token)

    def test_audit_reports_invalid_owner_tokens(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad @org/\n", ["a.md"])
        self.assertEqual(len(audit.issues), 1)
        issue = audit.issues[0]
        self.assertEqual((issue.line, issue.kind), (2, "invalid-owner"))
        self.assertIn("bad, @org/", issue.message)
        self.assertEqual(audit.owned, ("a.md",))
        self.assertEqual(audit.owner_file_counts, {"@ok": 1})


class TestCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @beta @alpha\n"
        files = ["b.py", "a.py", "c.md"]
        audit = audit_codeowners(content, files)
        self.assertEqual(list(audit.owner_file_counts), ["@alpha", "@beta", "@zed"])
        self.assertEqual(audit.owner_file_counts, {"@alpha": 2, "@beta": 2, "@zed": 1})
        again = audit_codeowners(content, list(reversed(files)))
        self.assertEqual(audit.owner_file_counts, again.owner_file_counts)
        self.assertEqual(audit.owned, again.owned)

    def test_coverage_fraction_and_percentage(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.go", "d.go"])
        self.assertEqual(audit.total, 4)
        self.assertEqual(audit.coverage, 0.5)
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_rounds_percentage_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.go", "c.go"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_codeowners("*.py @py\n", [])
        self.assertEqual(audit.total, 0)
        self.assertEqual(audit.coverage, 1.0)
        self.assertEqual(audit.owner_file_counts, {})

    def test_duplicate_and_unnormalized_paths_counted_once(self) -> None:
        audit = audit_codeowners("* @a\n", ["src/a.py", "./src/a.py", "src\\a.py"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.owner_file_counts, {"@a": 1})

    def test_fraction_type_not_used_for_coverage_value(self) -> None:
        audit = audit_codeowners("* @a\n", ["x"])
        self.assertNotIsInstance(audit.coverage, Fraction)


class TestPathNormalization(unittest.TestCase):
    def test_rejects_absolute_and_escaping_paths(self) -> None:
        for bad in ("/etc/passwd", "../x", "a/../../x", "C:\\x"):
            with self.assertRaises(ValueError, msg=bad):
                normalize_path(bad)

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(TypeError):
            normalize_path(3)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
