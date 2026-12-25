import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d25o4_197 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_file_owners,
    resolve_owners,
)

SAMPLE = """\
# global owner
*            @everyone
docs/        @docs-team
/src/core/   @alice
*.py         @py-team  # python files
"""


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_skipped_with_line_numbers(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual(
            rules,
            (
                CodeownersRule(2, "*", ("@everyone",)),
                CodeownersRule(3, "docs/", ("@docs-team",)),
                CodeownersRule(4, "/src/core/", ("@alice",)),
                CodeownersRule(5, "*.py", ("@py-team",)),
            ),
        )

    def test_pattern_without_owners(self) -> None:
        rules = parse_codeowners("docs/\n")
        self.assertEqual(rules, (CodeownersRule(1, "docs/", ()),))

    def test_escaped_hash_pattern_kept(self) -> None:
        rules = parse_codeowners("\\#notes @alice\n")
        self.assertEqual(rules[0].pattern, "\\#notes")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_codeowners(None)  # type: ignore[arg-type]

    def test_empty_content_has_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), ())


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@alice", "@org/team-x", "dev@example.com", "@a-b"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_handles(self) -> None:
        for token in ("alice", "@", "@-bad", "@bad-", "@org/", "not an email", "", "@a--b"):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_username_length_boundary(self) -> None:
        self.assertTrue(is_valid_owner("@" + "a" * 39))
        self.assertFalse(is_valid_owner("@" + "a" * 40))

    def test_non_string_is_invalid(self) -> None:
        self.assertFalse(is_valid_owner(None))  # type: ignore[arg-type]


class TestMatching(unittest.TestCase):
    def test_unanchored_name_matches_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.py", "a.py"))
        self.assertTrue(match_pattern("*.py", "pkg/sub/a.py"))
        self.assertFalse(match_pattern("*.py", "a.txt"))

    def test_anchored_pattern_only_matches_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build"))
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "src/build"))

    def test_slash_in_body_is_anchored(self) -> None:
        self.assertTrue(match_pattern("docs/api", "docs/api/x.md"))
        self.assertFalse(match_pattern("docs/api", "other/docs/api/x.md"))

    def test_directory_pattern_owns_contents(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/guide/intro.md"))
        self.assertFalse(match_pattern("docs/", "docs.md"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))

    def test_final_star_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/deep/a.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(match_pattern("apps/**", "apps/x/y.py"))
        self.assertFalse(match_pattern("apps/**", "other/apps/y.py"))

    def test_question_mark_single_character(self) -> None:
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file12.txt"))

    def test_empty_or_slash_only_pattern_matches_nothing(self) -> None:
        self.assertFalse(match_pattern("", "a"))
        self.assertFalse(match_pattern("/", "a"))

    def test_path_normalisation(self) -> None:
        self.assertTrue(match_pattern("/src/", "./src/a.py"))
        self.assertTrue(match_pattern("/src/", "/src/a.py"))

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            match_pattern("*", "")


class TestResolution(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = parse_codeowners(SAMPLE)

    def test_last_match_wins(self) -> None:
        self.assertEqual(resolve_owners(self.rules, "README.md"), ("@everyone",))
        self.assertEqual(resolve_owners(self.rules, "docs/a.md"), ("@docs-team",))
        self.assertEqual(resolve_owners(self.rules, "src/core/m.py"), ("@py-team",))
        self.assertEqual(resolve_owners(self.rules, "src/core/m.txt"), ("@alice",))

    def test_anchored_rule_does_not_match_nested_path(self) -> None:
        self.assertEqual(resolve_owners(self.rules, "lib/src/core/m.txt"), ("@everyone",))

    def test_no_match_gives_no_owners(self) -> None:
        rules = parse_codeowners("/docs/ @docs\n")
        self.assertEqual(resolve_owners(rules, "src/a.py"), ())

    def test_rule_without_owners_unowns_paths(self) -> None:
        rules = parse_codeowners("* @all\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/x.js"), ())
        self.assertEqual(resolve_owners(rules, "app.js"), ("@all",))

    def test_invalid_rule_is_skipped(self) -> None:
        rules = parse_codeowners("* @all\n*.py not-an-owner\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@all",))

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_owners(self.rules, "")


class TestAudit(unittest.TestCase):
    def test_partition_counts_and_coverage(self) -> None:
        content = "* @all\n/docs/ @docs\n/vendor/\n"
        paths = ["README.md", "docs/a.md", "vendor/x.js", "app.js", "docs/a.md"]
        result = audit_codeowners(content, paths)
        self.assertEqual(result.owned, ("README.md", "app.js", "docs/a.md"))
        self.assertEqual(result.unowned, ("vendor/x.js",))
        self.assertEqual(result.total, 4)
        self.assertEqual(result.coverage, Fraction(3, 4))
        self.assertEqual(result.owner_counts, {"@all": 2, "@docs": 1})
        self.assertFalse(result.ok)

    def test_unowned_files_reported(self) -> None:
        result = audit_codeowners("/src/ @dev\n", ["src/a.py", "README.md"])
        self.assertEqual(result.unowned, ("README.md",))
        self.assertEqual(result.owned, ("src/a.py",))
        self.assertEqual(result.coverage, Fraction(1, 2))

    def test_no_paths_full_coverage(self) -> None:
        result = audit_codeowners("* @all\n", [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.coverage, Fraction(1))
        self.assertEqual(result.owner_counts, {})
        self.assertTrue(result.ok)

    def test_fully_owned_is_ok(self) -> None:
        result = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertTrue(result.ok)
        self.assertEqual(result.coverage, Fraction(1))

    def test_shadowed_rule_detected(self) -> None:
        # The catch-all on line 3 wins for every tracked path, so lines 1 and 2
        # never win and are both shadowed by it.
        content = "/src/ @team-a\n/src/app.py @team-b\n* @all\n"
        result = audit_codeowners(content, ["src/app.py", "src/x.py"])
        kinds = [(i.line, i.kind) for i in result.issues]
        self.assertEqual(kinds, [(1, "shadowed"), (2, "shadowed")])
        self.assertTrue(all("line(s) 3" in i.message for i in result.issues))

    def test_shadowed_by_later_catch_all(self) -> None:
        content = "*.md @docs\n* @all\n"
        result = audit_codeowners(content, ["README.md"])
        self.assertEqual([(i.line, i.kind) for i in result.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", result.issues[0].message)

    def test_rule_with_no_matches_is_not_shadowed(self) -> None:
        result = audit_codeowners("/nothere/ @x\n", ["a.py"])
        self.assertEqual(result.issues, ())

    def test_invalid_owner_reported_and_ignored(self) -> None:
        content = "* @all\n*.py bogus\n"
        result = audit_codeowners(content, ["a.py"])
        self.assertEqual(result.owned, ("a.py",))
        self.assertEqual(result.owner_counts, {"@all": 1})
        self.assertEqual(len(result.issues), 1)
        issue = result.issues[0]
        self.assertEqual((issue.line, issue.kind), (2, "invalid-owner"))
        self.assertIn("bogus", issue.message)

    def test_rule_without_owners_reported(self) -> None:
        result = audit_codeowners("* @all\n/vendor/\n", ["vendor/a.js"])
        # Line 1 is overridden for every path by the later owner-less line 2.
        self.assertEqual(
            [(i.line, i.kind) for i in result.issues],
            [(1, "shadowed"), (2, "empty-owners")],
        )
        self.assertEqual(result.unowned, ("vendor/a.js",))

    def test_paths_are_deduplicated_and_sorted(self) -> None:
        result = audit_codeowners("* @all\n", ["b.py", "a.py", "b.py"])
        self.assertEqual(result.owned, ("a.py", "b.py"))

    def test_owner_counts_sorted_by_owner(self) -> None:
        result = audit_codeowners("* @zed @amy\n", ["x", "y"])
        self.assertEqual(list(result.owner_counts), ["@amy", "@zed"])
        self.assertEqual(result.owner_counts, {"@amy": 2, "@zed": 2})

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @all\n", [""])


class TestFileListResolution(unittest.TestCase):
    def test_resolves_every_path_sorted_and_deduplicated(self) -> None:
        rules = parse_codeowners(SAMPLE)
        result = resolve_file_owners(rules, ["src/core/m.py", "README.md", "README.md"])
        self.assertEqual(
            result,
            {"README.md": ("@everyone",), "src/core/m.py": ("@py-team",)},
        )
        self.assertEqual(list(result), ["README.md", "src/core/m.py"])

    def test_unowned_path_maps_to_empty_tuple(self) -> None:
        rules = parse_codeowners("/docs/ @docs\n/vendor/\n")
        result = resolve_file_owners(rules, ["docs/a.md", "vendor/x.js", "lib/y.py"])
        self.assertEqual(
            result,
            {"docs/a.md": ("@docs",), "lib/y.py": (), "vendor/x.js": ()},
        )

    def test_empty_file_list_gives_empty_mapping(self) -> None:
        self.assertEqual(resolve_file_owners(parse_codeowners("* @all\n"), []), {})

    def test_rejects_empty_path_in_list(self) -> None:
        with self.assertRaises(ValueError):
            resolve_file_owners(parse_codeowners("* @all\n"), ["a", ""])


class TestCoveragePercent(unittest.TestCase):
    def test_three_of_four_is_seventy_five_percent(self) -> None:
        result = audit_codeowners("/docs/ @docs\n", ["docs/a", "docs/b", "docs/c", "x"])
        self.assertEqual(result.coverage_percent, Fraction(75))

    def test_no_paths_is_one_hundred_percent(self) -> None:
        result = audit_codeowners("* @all\n", [])
        self.assertEqual(result.coverage_percent, Fraction(100))


if __name__ == "__main__":
    unittest.main()
