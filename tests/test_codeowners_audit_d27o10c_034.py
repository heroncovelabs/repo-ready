import unittest

from repo_ready.codeowners_audit_d27o10c_034 import (
    audit_codeowners,
    effective_owners,
    effective_rule,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    rule_matches,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_comment_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py-team\n")
        self.assertEqual([r.line for r in rules], [3])

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_without_owner_has_no_owners_and_no_invalid(self) -> None:
        rules = parse_codeowners("docs/ #no owner here\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())

    def test_hash_inside_token_is_not_a_comment(self) -> None:
        rules = parse_codeowners("a@b#c @x\n")
        self.assertEqual(rules[0].pattern, "a@b#c")

    def test_escaped_hash_pattern_is_a_pattern(self) -> None:
        rules = parse_codeowners("\\#notes @me\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertTrue(rule_matches("\\#notes", "a/#notes"))

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-x"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-lead"))
        self.assertFalse(is_valid_owner("@org/"))

    def test_normalize_rejects_escape_and_absolute(self) -> None:
        self.assertEqual(normalize_path("a\\b.txt"), "a/b.txt")
        with self.assertRaises(ValueError):
            normalize_path("../x")
        with self.assertRaises(ValueError):
            normalize_path("/etc/x")


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_never_overrides_later_one(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_invalid_rule_is_skipped_so_earlier_rule_wins(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_inline_comment_rule_owner_applies(self) -> None:
        content = "*.js @js-owner #This is an inline comment.\n"
        self.assertEqual(owners_of(content, "a/b.js"), ("@js-owner",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("apps/ @apps\n", "nested/apps/x.py"), ("@apps",))
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.js"), ("@js",))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("/docs/ @docs\n", "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of("/docs/ @docs\n", "src/docs/a.md"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "build/logs @logs\n"
        self.assertEqual(owners_of(content, "build/logs/x.log"), ("@logs",))
        self.assertEqual(owners_of(content, "src/build/logs/x.log"), ())

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())
        self.assertEqual(owners_of("/doc @d\n", "doc/a.md"), ("@d",))

    def test_directory_pattern_does_not_match_plain_file(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/start.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/build/t.md"), ())
        self.assertEqual(owners_of("/v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("/src/** @s\n", "src/a/b.py"), ("@s",))


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_shadowed(self) -> None:
        audit = audit_codeowners("*.py @a\n*.py @b\n", ["x.py", "pkg/y.py"])
        shadowed = [i for i in audit.issues if i.kind == "shadowed"]
        self.assertEqual([i.line for i in shadowed], [1])
        self.assertIn("line(s) 2", shadowed[0].message)

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        audit = audit_codeowners("* @a\n/web/ @w\n", ["web/x.js", "README.md"])
        self.assertEqual([i for i in audit.issues if i.kind == "shadowed"], [])

    def test_rule_matching_no_tracked_file_is_not_reported_shadowed(self) -> None:
        audit = audit_codeowners("*.rs @r\n", ["x.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_is_reported(self) -> None:
        audit = audit_codeowners("*.md @docs bad-owner\n", ["README.md"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])
        self.assertEqual(audit.issues[0].line, 1)
        self.assertIn("bad-owner", audit.issues[0].message)

    def test_inline_comment_is_not_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertTrue(audit.ok)


class TestUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        content = "/src/ @src\n"
        audit = audit_codeowners(content, ["src/a.py", "docs/b.md", "src/a.py"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("docs/b.md",))
        self.assertFalse(audit.ok)

    def test_file_cleared_by_ownerless_rule_is_unowned(self) -> None:
        audit = audit_codeowners("* @d\n/vendor/\n", ["vendor/x.c", "a.py"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertEqual(audit.owned, ("a.py",))

    def test_owner_counts_are_sorted_and_per_file(self) -> None:
        content = "* @zeta\n/web/ @alpha @zeta\n"
        audit = audit_codeowners(content, ["web/a.js", "web/b.js", "c.txt"])
        self.assertEqual(list(audit.owner_file_counts), ["@alpha", "@zeta"])
        self.assertEqual(audit.owner_file_counts, {"@alpha": 2, "@zeta": 3})

    def test_coverage_percentage(self) -> None:
        audit = audit_codeowners("/src/ @s\n", ["src/a", "src/b", "c", "d"])
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_is_hundred_without_files(self) -> None:
        self.assertEqual(audit_codeowners("* @d\n", []).coverage_percent, 100.0)

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        content = "* @d\n*.js @js\n"
        a = audit_codeowners(content, ["b.js", "a.md", "a.js"])
        b = audit_codeowners(content, ["a.js", "a.md", "b.js", "a.js"])
        self.assertEqual(a.owned, b.owned)
        self.assertEqual(a.unowned, b.unowned)
        self.assertEqual(a.owner_file_counts, b.owner_file_counts)
        self.assertEqual(a.coverage_percent, b.coverage_percent)

    def test_effective_rule_returns_winning_line(self) -> None:
        rules = parse_codeowners("* @a\n*.py @b\n")
        self.assertEqual(effective_rule(rules, "x.py").line, 2)
        self.assertIsNone(effective_rule(parse_codeowners("*.py @b\n"), "x.md"))


if __name__ == "__main__":
    unittest.main()
