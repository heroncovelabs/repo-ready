import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d25o4_057 import (
    CodeownersRule,
    OwnerCount,
    audit_codeowners,
    is_valid_owner,
    match_rule,
    parse_codeowners,
    resolve_owners,
    resolve_owners_for_paths,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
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

    def test_empty_content_has_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), ())
        self.assertEqual(parse_codeowners("\n\n# only a comment\n"), ())

    def test_line_numbers_count_blank_lines(self) -> None:
        rules = parse_codeowners("\n\n\n*.md @docs\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.md", ("@docs",)),))

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_non_string_content_rejected(self) -> None:
        for bad in (None, 3, b"*.py @py"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_codeowners(bad)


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

    def test_match_rule_returns_winning_rule(self) -> None:
        rules = parse_codeowners("*.py @py\n* @all\n")
        winner = match_rule(rules, "a.py")
        self.assertIsNotNone(winner)
        self.assertEqual((winner.line, winner.pattern), (2, "*"))
        self.assertIsNone(match_rule(parse_codeowners("*.py @py\n"), "a.go"))

    def test_match_rule_rejects_paths_outside_repository(self) -> None:
        rules = parse_codeowners("* @all\n")
        for bad in ("../x", "/abs/x"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    match_rule(rules, bad)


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


class TestAnchoring(unittest.TestCase):
    def test_unanchored_directory_matches_anywhere(self) -> None:
        content = "apps/ @apps\n"
        self.assertEqual(owners_of(content, "apps/x.py"), ("@apps",))
        self.assertEqual(owners_of(content, "nested/apps/x/y.py"), ("@apps",))

    def test_anchored_directory_matches_only_at_root(self) -> None:
        content = "/docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/a/b.md"), ("@docs",))
        self.assertEqual(owners_of(content, "src/docs/b.md"), ())

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build"), ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        content = "build/logs @logs\n"
        self.assertEqual(owners_of(content, "build/logs/x.log"), ("@logs",))
        self.assertEqual(owners_of(content, "src/build/logs/x.log"), ())

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())
        self.assertEqual(owners_of("/doc @d\n", "doc/a.md"), ("@d",))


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
        ):
            self.assertFalse(is_valid_owner(token), token)

    def test_audit_reports_invalid_owner_tokens(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad @org/\n", ["a.md"])
        kinds = [(issue.line, issue.kind) for issue in audit.issues]
        self.assertEqual(kinds, [(2, "invalid-owner")])
        self.assertIn("bad, @org/", audit.issues[0].message)

    def test_rule_valid_property(self) -> None:
        self.assertTrue(CodeownersRule(1, "*", ("@a",)).valid)
        self.assertFalse(CodeownersRule(1, "*", ("@a", "nope")).valid)
        self.assertEqual(
            CodeownersRule(1, "*", ("@a", "nope")).invalid_owners, ("nope",)
        )


class TestShadowing(unittest.TestCase):
    def test_rule_overridden_for_every_match_is_shadowed(self) -> None:
        audit = audit_codeowners("*.py @py\n* @all\n", ["a.py", "b.txt"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", audit.issues[0].message)

    def test_rule_winning_for_some_path_is_not_shadowed(self) -> None:
        audit = audit_codeowners(
            "/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"]
        )
        self.assertEqual(audit.issues, ())

    def test_duplicate_pattern_shadows_earlier_line(self) -> None:
        audit = audit_codeowners("/a/ @x\n/a/ @y\n", ["a/f"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_rule_matching_nothing_is_not_shadowed(self) -> None:
        audit = audit_codeowners("*.rs @rs\n* @all\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_rule_is_not_reported_as_shadowed(self) -> None:
        audit = audit_codeowners("*.py @py nope\n* @all\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "invalid-owner")])


class TestUnowned(unittest.TestCase):
    def test_unowned_paths_are_reported(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.md", "c/d.txt"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("b.md", "c/d.txt"))
        unowned_issues = [i for i in audit.issues if i.kind == "unowned"]
        self.assertEqual([i.line for i in unowned_issues], [0, 0])
        self.assertIn("b.md", unowned_issues[0].message)
        self.assertIn("c/d.txt", unowned_issues[1].message)
        self.assertFalse(audit.ok)

    def test_cleared_ownership_counts_as_unowned(self) -> None:
        audit = audit_codeowners("* @all\n/vendor/\n", ["a.py", "vendor/x.c"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("vendor/x.c",))

    def test_no_rules_means_everything_unowned(self) -> None:
        audit = audit_codeowners("", ["a", "b/c"])
        self.assertEqual(audit.owned, ())
        self.assertEqual(audit.unowned, ("a", "b/c"))
        self.assertEqual(audit.coverage, Fraction(0))
        self.assertEqual(audit.coverage_percent, 0.0)


class TestCoverage(unittest.TestCase):
    def test_exact_coverage_ratio(self) -> None:
        content = "*.py @py\n/vendor/\n"
        paths = ["a.py", "b.py", "vendor/c.py", "README.md", "./a.py"]
        audit = audit_codeowners(content, paths)
        self.assertEqual(audit.owned, ("a.py", "b.py"))
        self.assertEqual(audit.unowned, ("README.md", "vendor/c.py"))
        self.assertEqual(audit.total, 4)
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)
        self.assertFalse(audit.ok)

    def test_thirds_are_exact(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual(audit.coverage, Fraction(2, 3))
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_full_coverage_is_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertEqual(audit.coverage, 1)
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)

    def test_invalid_rule_does_not_grant_coverage(self) -> None:
        audit = audit_codeowners("* nobody\n", ["a"])
        self.assertEqual(audit.coverage, 0)
        self.assertEqual(audit.owned, ())
        self.assertEqual(audit.unowned, ("a",))

    def test_no_tracked_paths_is_fully_covered(self) -> None:
        audit = audit_codeowners("", [])
        self.assertEqual((audit.total, audit.coverage), (0, Fraction(1)))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, ())
        self.assertTrue(audit.ok)

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["../x"])


class TestResolveForPaths(unittest.TestCase):
    def test_maps_every_path_to_its_effective_owners(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/vendor/\n")
        result = resolve_owners_for_paths(
            rules, ["b.py", "a.txt", "vendor/x.c", "./b.py"]
        )
        self.assertEqual(
            result,
            {"a.txt": ("@all",), "b.py": ("@py",), "vendor/x.c": ()},
        )

    def test_empty_path_list_gives_empty_mapping(self) -> None:
        self.assertEqual(resolve_owners_for_paths(parse_codeowners("* @all\n"), []), {})

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            resolve_owners_for_paths(parse_codeowners("* @all\n"), ["../x"])


class TestOwnerCounts(unittest.TestCase):
    def test_counts_are_per_owner_and_sorted(self) -> None:
        content = "*.py @py @lead\n*.md @docs\n"
        audit = audit_codeowners(content, ["a.py", "b.py", "c.md", "d.txt"])
        self.assertEqual(
            audit.owner_counts,
            (
                OwnerCount("@docs", 1),
                OwnerCount("@lead", 2),
                OwnerCount("@py", 2),
            ),
        )

    def test_only_winning_rule_owners_are_counted(self) -> None:
        content = "* @all\n*.py @py\n"
        audit = audit_codeowners(content, ["a.py", "b.txt"])
        self.assertEqual(
            audit.owner_counts, (OwnerCount("@all", 1), OwnerCount("@py", 1))
        )

    def test_unowned_files_are_not_counted(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.md"])
        self.assertEqual(audit.owner_counts, (OwnerCount("@py", 1),))

    def test_results_are_deterministic(self) -> None:
        content = "*.py @py\n* @all\n"
        paths = ["z.py", "a.py", "m.txt"]
        self.assertEqual(
            audit_codeowners(content, paths), audit_codeowners(content, paths)
        )


if __name__ == "__main__":
    unittest.main()
