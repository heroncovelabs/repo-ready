import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d26o7b_084 import (
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class ParseTests(unittest.TestCase):
    def test_comment_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-owner\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_without_owners_yields_no_owner(self) -> None:
        rules = parse_codeowners("*.js #no owner here @someone\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(owners_of("*.js #no owner here @someone\n", "a.js"), ())

    def test_inline_comment_text_is_not_reported_as_invalid(self) -> None:
        audit = audit_codeowners("*.js @js-owner # not-an-owner!! bad\n", ["a.js"])
        self.assertEqual(audit.issues, ())

    def test_escaped_hash_pattern_is_literal(self) -> None:
        self.assertTrue(pattern_matches("\\#notes", "#notes"))
        self.assertFalse(pattern_matches("\\#notes", "notes"))

    def test_owner_tokens_kept_verbatim_for_audit(self) -> None:
        rules = parse_codeowners("*.md @good @bad-- user@example.com\n")
        self.assertEqual(rules[0].owners, ("@good", "@bad--", "user@example.com"))
        self.assertEqual(rules[0].invalid_owners, ("@bad--",))


class PrecedenceTests(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/app.py @app\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@app",))
        self.assertEqual(owners_of(content, "src/other.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))

    def test_later_rule_wins_even_when_earlier_is_more_specific(self) -> None:
        content = "/src/app.py @specific\n* @late\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@late",))

    def test_winning_rule_without_owners_leaves_path_unowned(self) -> None:
        content = "* @team\ndocs/ \n"
        self.assertEqual(owners_of(content, "docs/a.md"), ())
        self.assertEqual(owners_of(content, "lib/a.py"), ("@team",))

    def test_invalid_rule_is_ignored_when_resolving(self) -> None:
        content = "* @team\n*.py @bad--owner\n"
        self.assertEqual(owners_of(content, "a.py"), ("@team",))


class AnchoringTests(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build.log", "build.log"))
        self.assertTrue(pattern_matches("build.log", "a/b/build.log"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("/build.log", "build.log"))
        self.assertFalse(pattern_matches("/build.log", "a/build.log"))

    def test_middle_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("docs/guide.md", "docs/guide.md"))
        self.assertFalse(pattern_matches("docs/guide.md", "x/docs/guide.md"))

    def test_directory_name_owns_its_contents_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("logs", "a/logs/today.txt"))
        self.assertTrue(pattern_matches("logs/", "a/logs/today.txt"))

    def test_trailing_slash_does_not_match_plain_file(self) -> None:
        self.assertFalse(pattern_matches("logs/", "logs"))
        self.assertTrue(pattern_matches("/logs/", "logs/x"))
        self.assertFalse(pattern_matches("/logs/", "a/logs/x"))

    def test_final_star_matches_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/b.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(pattern_matches("**/secrets", "a/b/secrets/key"))
        self.assertTrue(pattern_matches("docs/**", "docs/a/b.md"))
        self.assertFalse(pattern_matches("docs/**", "other/docs.md"))

    def test_question_mark_and_star_do_not_cross_slash(self) -> None:
        self.assertTrue(pattern_matches("file?.txt", "x/file1.txt"))
        self.assertFalse(pattern_matches("a*b", "a/b"))
        self.assertTrue(pattern_matches("a*b", "x/aZZb"))

    def test_path_normalisation(self) -> None:
        self.assertEqual(normalize_path("/src/x.py"), "src/x.py")
        self.assertTrue(pattern_matches("/src/x.py", "./src/x.py"))


class DeadRuleTests(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        content = "*.py @a\nmain.py @b\n*.py @c\n"
        audit = audit_codeowners(content, ["main.py", "lib.py"])
        shadowed = [i for i in audit.issues if i.kind == "shadowed"]
        self.assertEqual([i.line for i in shadowed], [1, 2])

    def test_partly_overridden_rule_is_not_shadowed(self) -> None:
        content = "*.py @a\nmain.py @b\n"
        audit = audit_codeowners(content, ["main.py", "lib.py"])
        self.assertEqual([i for i in audit.issues if i.kind == "shadowed"], [])

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["main.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_rule_is_reported_not_shadowed(self) -> None:
        content = "*.py @bad--owner\n"
        audit = audit_codeowners(content, ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])
        self.assertEqual(audit.issues[0].line, 1)

    def test_invalid_owner_handles_are_reported(self) -> None:
        audit = audit_codeowners("*.py @ok @-bad\n", ["a.py"])
        self.assertEqual(audit.issues[0].kind, "invalid-owner")
        self.assertIn("@-bad", audit.issues[0].message)

    def test_owner_validity_rules(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("@a--b"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))
        self.assertFalse(is_valid_owner("octocat"))


class UnownedAndCoverageTests(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        content = "docs/ @docs\n"
        audit = audit_codeowners(content, ["docs/a.md", "src/main.py"])
        self.assertEqual(audit.owned, ("docs/a.md",))
        self.assertEqual(audit.unowned, ("src/main.py",))
        self.assertFalse(audit.ok)

    def test_no_rules_leaves_everything_unowned(self) -> None:
        audit = audit_codeowners("# nothing here\n", ["a", "b/c"])
        self.assertEqual(audit.unowned, ("a", "b/c"))
        self.assertEqual(audit.coverage, Fraction(0))

    def test_duplicate_paths_are_counted_once(self) -> None:
        audit = audit_codeowners("* @x\n", ["a.py", "./a.py", "/a.py"])
        self.assertEqual(audit.total, 1)

    def test_owner_counts_are_sorted_and_per_file(self) -> None:
        content = "* @zed\n*.py @amy @zed\n"
        audit = audit_codeowners(content, ["b.txt", "a.py", "c.py"])
        self.assertEqual(audit.owner_counts, (("@amy", 2), ("@zed", 3)))

    def test_coverage_fraction_and_percent(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.txt", "d.txt"])
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_percent_rounded_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_empty_tracked_set_is_fully_covered(self) -> None:
        audit = audit_codeowners("* @x\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)

    def test_audit_is_deterministic(self) -> None:
        paths = ["z.py", "a.py", "m/b.py", "a.py"]
        content = "* @x\n*.py @y\n"
        first = audit_codeowners(content, paths)
        second = audit_codeowners(content, list(reversed(paths)))
        self.assertEqual(first, second)
        self.assertEqual(first.owned, ("a.py", "m/b.py", "z.py"))


if __name__ == "__main__":
    unittest.main()
