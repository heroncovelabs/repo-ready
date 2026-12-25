import unittest

from repo_ready.codeowners_audit_d25o4_172 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py-team",)),))

    def test_inline_comment_after_rule_yields_no_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_directly_after_pattern_leaves_rule_unowned(self) -> None:
        rules = parse_codeowners("*.js #This is an inline comment @ghost\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))
        self.assertEqual(owners_of("*.js #note\n", "a.js"), ())

    def test_comment_is_not_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner # not-an-owner !!\n", ["a.js"])
        self.assertEqual(audit.issues, ())

    def test_escaped_hash_is_a_literal_pattern(self) -> None:
        rules = parse_codeowners("\\#notes @me\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py-team\nsrc/*.py @src-team\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src-team",))
        self.assertEqual(owners_of(content, "tests/app.py"), ("@py-team",))
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))

    def test_later_rule_overrides_earlier_for_same_path(self) -> None:
        content = "/docs/ @docs-a\n/docs/ @docs-b\n"
        self.assertEqual(owners_of(content, "docs/x.md"), ("@docs-b",))

    def test_rule_without_owners_unowns_path(self) -> None:
        content = "* @team\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/lib.c"), ("@team",))

    def test_rule_with_invalid_owner_is_ignored_for_resolution(self) -> None:
        content = "* @team\n*.md @not valid!\n"
        self.assertEqual(owners_of(content, "README.md"), ("@team",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        content = "build.log @logs\n"
        self.assertEqual(owners_of(content, "build.log"), ("@logs",))
        self.assertEqual(owners_of(content, "a/b/build.log"), ("@logs",))
        self.assertEqual(owners_of(content, "a/build.log.bak"), ())

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/build.log @logs\n"
        self.assertEqual(owners_of(content, "build.log"), ("@logs",))
        self.assertEqual(owners_of(content, "a/build.log"), ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        content = "docs/*.md @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "x/docs/a.md"), ())

    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        content = "logs/ @logs\n"
        self.assertEqual(owners_of(content, "logs/x.txt"), ("@logs",))
        self.assertEqual(owners_of(content, "app/logs/x.txt"), ("@logs",))
        self.assertEqual(owners_of(content, "logs"), ())

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        content = "/src/core @core\n"
        self.assertEqual(owners_of(content, "src/core/deep/file.py"), ("@core",))
        self.assertEqual(owners_of(content, "src/core"), ("@core",))
        self.assertEqual(owners_of(content, "src/corey/file.py"), ())

    def test_star_does_not_cross_directories(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "**/secrets/** @sec\n"
        self.assertEqual(owners_of(content, "secrets/a"), ("@sec",))
        self.assertEqual(owners_of(content, "x/y/secrets/a/b"), ("@sec",))

    def test_question_mark_matches_one_character(self) -> None:
        content = "file?.txt @q\n"
        self.assertEqual(owners_of(content, "file1.txt"), ("@q",))
        self.assertEqual(owners_of(content, "file10.txt"), ())


class TestDeadRulesAndUnowned(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        content = "*.py @first\n*.py @second\n"
        audit = audit_codeowners(content, ["a.py", "b/c.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_rule_that_wins_somewhere_is_not_shadowed(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        audit = audit_codeowners(content, ["a.py", "src/b.py", "doc.md"])
        self.assertEqual(audit.issues, ())

    def test_rule_matching_no_tracked_file_is_not_reported_as_shadowed(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_is_reported(self) -> None:
        audit = audit_codeowners("*.py @good @bad_user\n*.md notanemail\n", ["a.py"])
        kinds = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(kinds, [(1, "invalid-owner"), (2, "invalid-owner")])

    def test_unowned_files_are_listed_sorted(self) -> None:
        content = "/src/ @src\n"
        audit = audit_codeowners(content, ["src/a.py", "z.txt", "README.md", "src/a.py"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md", "z.txt"))
        self.assertFalse(audit.ok)

    def test_rule_without_owners_is_listed_as_unowned(self) -> None:
        audit = audit_codeowners("* @team\n/vendor/\n", ["vendor/x.c", "src/y.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))


class TestCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_deterministic_and_sorted(self) -> None:
        content = "* @zeta\n*.py @alpha @beta\n/docs/ @alpha\n"
        paths = ["b.py", "a.py", "docs/x.md", "img.png", "docs/y.py"]
        audit = audit_codeowners(content, paths)
        self.assertEqual(
            audit.owner_counts,
            (("@alpha", 4), ("@beta", 2), ("@zeta", 1)),
        )
        again = audit_codeowners(content, list(reversed(paths)))
        self.assertEqual(again.owner_counts, audit.owner_counts)

    def test_coverage_percentage(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c", "d"])
        self.assertEqual(audit.total, 4)
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        audit = audit_codeowners("/a/ @x\n", ["a/1", "b", "c"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_codeowners("* @x\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)


class TestHelpers(unittest.TestCase):
    def test_valid_owner_forms(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))

    def test_normalize_path_rejects_escape(self) -> None:
        self.assertEqual(normalize_path("./src\\a.py"), "src/a.py")
        with self.assertRaises(ValueError):
            normalize_path("../outside")
        with self.assertRaises(ValueError):
            normalize_path("/abs/path")


if __name__ == "__main__":
    unittest.main()
