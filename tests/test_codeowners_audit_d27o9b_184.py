import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27o9b_184 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_blank_and_full_line_comments(self) -> None:
        rules = parse_codeowners(
            "# leading comment\n\n*.py @py-team\n   # indented comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py-team",)),
                CodeownersRule(5, "docs/", ("@org/docs", "dev@example.com")),
                CodeownersRule(6, "\\#notes", ("@me",)),
                CodeownersRule(7, "/empty", ()),
            ),
        )

    def test_hash_after_rule_starts_inline_comment(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))

    def test_comment_text_is_not_an_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner #bad owner text @@\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.rules[0].owners, ("@js-owner",))
        self.assertEqual(owners_of("*.js #only a comment\n", "a.js"), ())

    def test_hash_glued_to_owner_ends_the_owner_list(self) -> None:
        self.assertEqual(
            parse_codeowners("*.js @js-owner#note\n"),
            (CodeownersRule(1, "*.js", ("@js-owner",)),),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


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

    def test_line_with_invalid_owner_is_skipped(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_match_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestAnchoring(unittest.TestCase):
    def test_slash_free_pattern_is_unanchored(self) -> None:
        content = "apps/ @apps\n"
        self.assertEqual(owners_of(content, "apps/x.py"), ("@apps",))
        self.assertEqual(owners_of(content, "nested/apps/x/y.py"), ("@apps",))

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/a/b.md"), ("@docs",))
        self.assertEqual(owners_of(content, "src/docs/b.md"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "build/logs @logs\n"
        self.assertEqual(owners_of(content, "build/logs/x.log"), ("@logs",))
        self.assertEqual(owners_of(content, "src/build/logs/x.log"), ())

    def test_unanchored_file_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("Makefile @build\n", "a/b/Makefile"), ("@build",))
        self.assertEqual(owners_of("Makefile @build\n", "a/Makefile.bak"), ())

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())
        self.assertEqual(owners_of("/doc @d\n", "doc/a.md"), ("@d",))


class TestWildcards(unittest.TestCase):
    def test_extension_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.js"), ("@js",))
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.jsx"), ())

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


class TestDirectoryPatterns(unittest.TestCase):
    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build"), ())

    def test_directory_pattern_matches_nested_file_names(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build/out.bin"), ("@b",))


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_dead(self) -> None:
        content = "*.py @early\n/src/ @src\n*.py @late\n"
        audit = audit_codeowners(content, ["src/a.py", "b.py"])
        dead = [i for i in audit.issues if i.kind == "dead-rule"]
        self.assertEqual([(i.line, i.message) for i in dead], [
            (1, "*.py: every matching path is overridden by line(s) 3"),
            (2, "/src/: every matching path is overridden by line(s) 3"),
        ])

    def test_partly_overridden_rule_is_not_dead(self) -> None:
        content = "* @default\n*.py @py\n/docs/ @docs\n"
        audit = audit_codeowners(content, ["a.py", "x.txt", "docs/x.md"])
        self.assertEqual([i for i in audit.issues if i.kind == "dead-rule"], [])

    def test_rule_matching_no_tracked_file_is_not_reported(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_rule_is_reported_as_invalid_not_dead(self) -> None:
        audit = audit_codeowners("*.py @ok\n*.py @bad-\n", ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])


class TestUnowned(unittest.TestCase):
    def test_unowned_paths_are_listed_and_dedupe_sorted(self) -> None:
        content = "*.py @py\n"
        audit = audit_codeowners(content, ["z.md", "a.py", "a.py", "./b.md"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("b.md", "z.md"))
        self.assertFalse(audit.ok)

    def test_clearing_rule_makes_path_unowned(self) -> None:
        audit = audit_codeowners("* @default\n/vendor/\n", ["vendor/x.c", "src/m.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertEqual(audit.owned, ("src/m.c",))

    def test_ok_when_everything_owned_and_no_issues(self) -> None:
        self.assertTrue(audit_codeowners("* @all\n", ["a", "b/c"]).ok)


class TestOwnerSyntax(unittest.TestCase):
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
            "@a#b",
        ):
            self.assertFalse(is_valid_owner(token), token)

    def test_audit_reports_invalid_owner_tokens(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad @org/\n", ["a.md"])
        self.assertEqual(len(audit.issues), 1)
        issue = audit.issues[0]
        self.assertEqual((issue.line, issue.kind), (2, "invalid-owner"))
        self.assertIn("bad, @org/", issue.message)


class TestCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @amy @zed\n/docs/ @amy\n"
        paths = ["b.py", "a.py", "docs/x.md", "c.txt", "d.txt"]
        audit = audit_codeowners(content, paths)
        self.assertEqual(list(audit.owner_counts), ["@amy", "@zed"])
        # "* @zed" wins c.txt, d.txt; "*.py @amy @zed" wins a.py, b.py;
        # "/docs/ @amy" wins docs/x.md.
        self.assertEqual(audit.owner_counts, {"@amy": 3, "@zed": 4})
        again = audit_codeowners(content, reversed(paths))
        self.assertEqual(audit.owner_counts, again.owner_counts)
        self.assertEqual(audit.owned, again.owned)

    def test_coverage_is_exact_fraction_and_percent(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(audit.total, 4)
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_of_no_tracked_paths_is_full(self) -> None:
        audit = audit_codeowners("*.py @py\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.owner_counts, {})


if __name__ == "__main__":
    unittest.main()
