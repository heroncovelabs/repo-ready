import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d25o6a_121 import (
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_blank_and_full_line_comments(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_without_owner_yields_no_owner(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())
        self.assertEqual(owners_of("*.js #no owner here\n", "a.js"), ())

    def test_inline_comment_is_not_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner #bad!token @@x\n", ["a.js"])
        self.assertEqual([i.kind for i in audit.issues], [])

    def test_escaped_hash_pattern_is_not_a_comment(self) -> None:
        rules = parse_codeowners("\\#literal @x\n")
        self.assertEqual(rules[0].pattern, "\\#literal")
        self.assertEqual(rules[0].owners, ("@x",))

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@org/"))
        self.assertFalse(is_valid_owner("notanowner"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))

    def test_normalize_path(self) -> None:
        self.assertEqual(normalize_path("./src//a.py"), "src/a.py")
        with self.assertRaises(ValueError):
            normalize_path("../outside")


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/*.py @src\n"
        self.assertEqual(owners_of(content, "src/a.py"), ("@src",))
        self.assertEqual(owners_of(content, "lib/b.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_in_file_decides_not_specificity(self) -> None:
        content = "src/*.py @src\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/a.py"), ("@py",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @all\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/x.c"), ())
        self.assertEqual(owners_of(content, "app.c"), ("@all",))

    def test_invalid_rule_is_ignored_for_resolution(self) -> None:
        content = "* @all\n*.py @bad!handle\n"
        self.assertEqual(owners_of(content, "a.py"), ("@all",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("docs @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs @d\n", "x/y/docs/a.md"), ("@d",))
        self.assertEqual(owners_of("*.log @l\n", "a/b/c.log"), ("@l",))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("/docs @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("/docs @d\n", "x/docs/a.md"), ())

    def test_middle_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("apps/web @w\n", "apps/web/x.ts"), ("@w",))
        self.assertEqual(owners_of("apps/web @w\n", "other/apps/web/x.ts"), ())

    def test_trailing_slash_is_directory_only(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build/out/x.o"), ("@b",))
        self.assertEqual(owners_of("build/ @b\n", "build"), ())
        self.assertEqual(owners_of("build/ @b\n", "src/build"), ())  # a file, not a directory
        self.assertEqual(owners_of("build/ @b\n", "src/build/x.o"), ("@b",))

    def test_star_segment_only_matches_direct_children(self) -> None:
        content = "/docs/* @d\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@d",))
        self.assertEqual(owners_of(content, "docs/sub/deep.md"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/logs/* @l\n", "a/b/logs/x.txt"), ("@l",))
        self.assertEqual(owners_of("docs/** @d\n", "docs/a/b.md"), ("@d",))
        self.assertEqual(owners_of("docs/** @d\n", "docs"), ())

    def test_question_mark_and_star_do_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("/a?c @x\n", "abc"), ("@x",))
        self.assertEqual(owners_of("/a?c @x\n", "a/c"), ())
        self.assertEqual(owners_of("/a*.md @x\n", "a/b.md"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_are_reported(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual(audit.owned, ("src/a", "src/b"))
        self.assertEqual(audit.unowned, ("c",))
        self.assertFalse(audit.ok)

    def test_paths_with_explicit_empty_owner_are_unowned(self) -> None:
        audit = audit_codeowners("* @all\n/vendor/\n", ["vendor/x", "a"])
        self.assertEqual(audit.unowned, ("vendor/x",))
        self.assertEqual(audit.owned, ("a",))

    def test_invalid_owner_is_reported_with_line(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad@@ @org/\n", ["a.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertEqual(audit.owned, ("a.md",))
        self.assertEqual(audit.owner_counts, {"@ok": 1})

    def test_shadowed_dead_rule_is_reported(self) -> None:
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [])
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/gen/b.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_unmatched_dead_rule_is_reported(self) -> None:
        audit = audit_codeowners("/missing/ @m\n* @all\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "unmatched")])

    def test_rule_matching_only_overridden_files_is_dead(self) -> None:
        audit = audit_codeowners("* @a\n*.py @b\n*.py @c\n", ["x.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed"), (2, "shadowed")])

    def test_clean_file_has_no_issues(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertTrue(audit.ok)
        self.assertEqual(audit.issues, ())

    def test_owner_counts_are_per_owner_and_deterministic(self) -> None:
        content = "* @zed\n*.py @amy @zed\n/docs/ @amy\n"
        paths = ["b.py", "a.py", "docs/x.md", "README.md", "src/c.py"]
        first = audit_codeowners(content, paths)
        second = audit_codeowners(content, list(reversed(paths)))
        self.assertEqual(dict(first.owner_counts), {"@amy": 4, "@zed": 4})
        self.assertEqual(list(first.owner_counts), ["@amy", "@zed"])
        self.assertEqual(first.owned, second.owned)
        self.assertEqual(first.issues, second.issues)

    def test_duplicate_tracked_paths_are_counted_once(self) -> None:
        audit = audit_codeowners("* @a\n", ["x", "./x", "/x"])
        self.assertEqual(audit.total, 1)
        self.assertEqual(dict(audit.owner_counts), {"@a": 1})

    def test_coverage_fraction_and_percentage(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c", "d"])
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        audit = audit_codeowners("/a @x\n", ["a", "b", "c"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_empty_tracked_set_is_fully_covered(self) -> None:
        audit = audit_codeowners("", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)


if __name__ == "__main__":
    unittest.main()
