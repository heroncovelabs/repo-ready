import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27o9a_133 import (
    Rule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


def dead_lines(content: str, files: list[str]) -> list[int]:
    return [i.line for i in audit_codeowners(content, files).issues if i.kind == "dead"]


class TestParsing(unittest.TestCase):
    def test_full_line_and_blank_comments_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   # indented\n*.py @py\n")
        self.assertEqual(rules, (Rule(4, "*.py", ("@py",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (Rule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_directly_after_pattern_has_no_owners(self) -> None:
        rules = parse_codeowners("*.js #note @js-owner\n")
        self.assertEqual(rules, (Rule(1, "*.js", ()),))

    def test_escaped_hash_is_a_pattern_not_a_comment(self) -> None:
        self.assertEqual(
            parse_codeowners("\\#notes @me\n"), (Rule(1, "\\#notes", ("@me",)),)
        )
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_validity(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/app.py @app\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@app",))
        self.assertEqual(owners_of(content, "src/other.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))

    def test_later_rule_overrides_earlier_regardless_of_specificity(self) -> None:
        content = "src/app.py @specific\n* @general\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@general",))

    def test_invalid_owner_rule_is_skipped_during_resolution(self) -> None:
        content = "* @team\n*.py notanowner\n"
        self.assertEqual(owners_of(content, "a.py"), ("@team",))

    def test_rule_without_owners_makes_file_unowned(self) -> None:
        content = "* @team\nvendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.js"), ())
        self.assertEqual(owners_of(content, "src/lib.js"), ("@team",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        content = "*.log @logs\n"
        self.assertEqual(owners_of(content, "a.log"), ("@logs",))
        self.assertEqual(owners_of(content, "x/y/z.log"), ("@logs",))

    def test_pattern_with_inner_slash_is_anchored_to_root(self) -> None:
        content = "docs/*.md @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "other/docs/a.md"), ())

    def test_leading_slash_anchors_pattern(self) -> None:
        content = "/build @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "src/build/out.o"), ())

    def test_directory_name_without_slash_matches_nested_dirs(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "src/build/out.o"), ("@build",))

    def test_trailing_slash_pattern_does_not_match_plain_file(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build"), ())

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        content = "/docs @docs\n"
        self.assertEqual(owners_of(content, "docs/deep/er/x.md"), ("@docs",))

    def test_star_segment_covers_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "/**/test_*.py @tests\n"
        self.assertEqual(owners_of(content, "test_x.py"), ("@tests",))
        self.assertEqual(owners_of(content, "a/b/test_x.py"), ("@tests",))

    def test_question_mark_does_not_cross_slash(self) -> None:
        content = "/a?c @q\n"
        self.assertEqual(owners_of(content, "abc"), ("@q",))
        self.assertEqual(owners_of(content, "a/c"), ())


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_dead(self) -> None:
        content = "*.py @early\n*.py @late\n"
        audit = audit_codeowners(content, ["a.py", "b.py"])
        self.assertEqual(
            [(i.line, i.kind, i.message) for i in audit.issues],
            [(1, "dead", "*.py: every matching path is overridden by line(s) 2")],
        )

    def test_rule_matching_nothing_is_reported_dead(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(
            [(i.line, i.kind) for i in audit.issues], [(1, "dead")]
        )

    def test_partially_effective_rule_is_not_dead(self) -> None:
        content = "docs/ @docs\ndocs/a.md @a\n"
        self.assertEqual(dead_lines(content, ["docs/a.md", "docs/b.md"]), [])

    def test_invalid_owner_rule_reported_as_invalid_not_dead(self) -> None:
        audit = audit_codeowners("*.py bad-owner\n", ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])
        self.assertEqual(audit.issues[0].line, 1)

    def test_invalid_owner_token_is_reported_with_line(self) -> None:
        audit = audit_codeowners("* @ok\n*.py @ok nope\n", ["a.py"])
        invalid = [i for i in audit.issues if i.kind == "invalid-owner"]
        self.assertEqual([(i.line, i.message) for i in invalid],
                         [(2, "*.py: invalid owner(s) nope")])

    def test_inline_comment_text_is_not_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))


class TestUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_are_listed_and_not_counted(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["b.txt", "a.py", "a.py", "c.md"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("b.txt", "c.md"))
        self.assertEqual(audit.total, 3)
        self.assertFalse(audit.ok)

    def test_files_are_normalized_and_sorted(self) -> None:
        audit = audit_codeowners("* @all\n", ["./z.txt", "a/b.txt", "a\\b.txt"])
        self.assertEqual(audit.owned, ("a/b.txt", "z.txt"))

    def test_owner_counts_are_per_owner_and_deterministic(self) -> None:
        content = "* @team-a @team-b\n*.py @py\n"
        files = ["x.py", "y.py", "z.md", "w.txt"]
        audit = audit_codeowners(content, files)
        self.assertEqual(
            audit.owner_counts,
            (("@py", 2), ("@team-a", 2), ("@team-b", 2)),
        )
        self.assertEqual(audit_codeowners(content, reversed(files)).owner_counts,
                         audit.owner_counts)

    def test_coverage_is_exact_fraction_and_percent(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md"])
        self.assertEqual(audit.coverage, Fraction(2, 3))
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_codeowners("* @all\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.unowned, ())

    def test_clean_audit_is_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a.py"])
        self.assertTrue(audit.ok)
        self.assertEqual(audit.issues, ())


if __name__ == "__main__":
    unittest.main()
