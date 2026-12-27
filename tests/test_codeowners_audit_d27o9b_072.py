import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27o9b_072 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_blank_and_comment_lines(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_words_are_not_reported_as_invalid(self) -> None:
        audit = audit_codeowners("*.js #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.rules[0].owners, ())
        self.assertFalse([i for i in audit.issues if i.kind == "invalid-owner"])

    def test_inline_comment_after_pattern_only_leaves_unowned(self) -> None:
        self.assertEqual(owners_of("*.js # no owner here\n", "a.js"), ())

    def test_escaped_hash_is_a_pattern(self) -> None:
        rules = parse_codeowners("\\#notes @me\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@bad-"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))
        self.assertFalse(is_valid_owner("@org/"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/*.py @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "a.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/a.py"), ("@src",))

    def test_later_rule_overrides_earlier_directory_rule(self) -> None:
        content = "/src/ @team-a\n/src/gen/ @team-b\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@team-a",))
        self.assertEqual(owners_of(content, "src/gen/x.py"), ("@team-b",))

    def test_empty_owner_rule_makes_path_unowned(self) -> None:
        content = "* @everyone\ndocs/\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ())
        self.assertEqual(owners_of(content, "src/a.py"), ("@everyone",))

    def test_invalid_rule_is_ignored_for_resolution(self) -> None:
        content = "* @everyone\n*.py not-an-owner\n"
        self.assertEqual(owners_of(content, "a.py"), ("@everyone",))

    def test_multiple_owners_are_all_returned(self) -> None:
        self.assertEqual(
            owners_of("*.md @docs dev@example.com @org/writers\n", "README.md"),
            ("@docs", "dev@example.com", "@org/writers"),
        )


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build @ci\n", "build/out.bin"), ("@ci",))
        self.assertEqual(owners_of("build @ci\n", "a/b/build"), ("@ci",))
        self.assertEqual(owners_of("build @ci\n", "a/rebuild.txt"), ())

    def test_anchored_pattern_only_matches_at_root(self) -> None:
        self.assertEqual(owners_of("/build @ci\n", "build/x"), ("@ci",))
        self.assertEqual(owners_of("/build @ci\n", "a/build/x"), ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        self.assertEqual(owners_of("docs/api @d\n", "docs/api/x.md"), ("@d",))
        self.assertEqual(owners_of("docs/api @d\n", "other/docs/api/x.md"), ())

    def test_directory_pattern_owns_contents_recursively(self) -> None:
        self.assertEqual(owners_of("/lib @l\n", "lib/a/b/c.py"), ("@l",))

    def test_trailing_slash_is_directory_only(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "logs/a.txt"), ("@l",))
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())

    def test_final_star_matches_direct_children_only(self) -> None:
        content = "docs/* @d\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@d",))
        self.assertEqual(owners_of(content, "docs/build/troubleshoot.md"), ())

    def test_star_and_question_do_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("/*.py @p\n", "a.py"), ("@p",))
        self.assertEqual(owners_of("/*.py @p\n", "src/a.py"), ())
        self.assertEqual(owners_of("/?.txt @q\n", "a.txt"), ("@q",))
        self.assertEqual(owners_of("/?.txt @q\n", "ab.txt"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/logs @l\n", "logs/x"), ("@l",))
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("apps/**/x.py @a\n", "apps/x.py"), ("@a",))
        self.assertEqual(owners_of("apps/**/x.py @a\n", "apps/p/q/x.py"), ("@a",))
        self.assertEqual(owners_of("apps/** @a\n", "apps/p/q.py"), ("@a",))

    def test_character_class(self) -> None:
        self.assertEqual(owners_of("*.[ch] @c\n", "main.c"), ("@c",))
        self.assertEqual(owners_of("*.[ch] @c\n", "main.h"), ("@c",))
        self.assertEqual(owners_of("*.[ch] @c\n", "main.py"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_are_reported(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "README.md", "docs/x.md"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("README.md", "docs/x.md"))
        self.assertFalse(audit.ok)

    def test_assignments_cover_every_path(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["b.txt", "a.py"])
        self.assertEqual(audit.assignments, (("a.py", ("@py",)), ("b.txt", ())))

    def test_dead_rule_is_shadowed(self) -> None:
        audit = audit_codeowners("*.py @old\n*.py @new\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", audit.issues[0].message)

    def test_rule_matching_nothing_is_unmatched(self) -> None:
        audit = audit_codeowners("/gone/ @x\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "unmatched")])

    def test_partly_overridden_rule_is_not_shadowed(self) -> None:
        audit = audit_codeowners("* @all\n/a.py @a\n", ["a.py", "b.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_is_reported_with_line(self) -> None:
        audit = audit_codeowners("# c\n*.py @ok bad-owner\n", ["a.py"])
        self.assertEqual(len(audit.issues), 1)
        self.assertEqual(audit.issues[0].line, 2)
        self.assertEqual(audit.issues[0].kind, "invalid-owner")
        self.assertIn("bad-owner", audit.issues[0].message)
        self.assertEqual(audit.owned, ())

    def test_owner_file_counts_are_sorted_and_multi_counted(self) -> None:
        content = "* @zed\n*.py @amy @zed\n"
        audit = audit_codeowners(content, ["b.md", "a.py", "c.py", "d.txt"])
        self.assertEqual(audit.owner_file_counts, (("@amy", 2), ("@zed", 4)))

    def test_coverage_fraction_and_percent(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)
        self.assertEqual(audit.total, 4)

    def test_coverage_third_rounds_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_no_tracked_paths_is_fully_covered(self) -> None:
        audit = audit_codeowners("*.py @py\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.unowned, ())

    def test_paths_are_deduplicated_and_sorted(self) -> None:
        audit = audit_codeowners("* @all\n", ["b", "a", "./a", "b"])
        self.assertEqual(audit.owned, ("a", "b"))

    def test_deterministic_output(self) -> None:
        content = "* @x\n*.py @y\n/docs/ @z\n"
        paths = ["docs/a.md", "a.py", "z.txt"]
        first = audit_codeowners(content, paths)
        second = audit_codeowners(content, list(reversed(paths)))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
