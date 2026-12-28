import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27n2_122 import (
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_for(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_comment_and_blank_lines_are_skipped_and_line_numbers_kept(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py\n")
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].line, 3)
        self.assertEqual(rules[0].pattern, "*.py")

    def test_inline_comment_is_not_an_owner(self) -> None:
        rule = parse_codeowners("*.js @js-owner #This is an inline comment.\n")[0]
        self.assertEqual(rule.owners, ("@js-owner",))
        self.assertEqual(rule.invalid_owners, ())

    def test_inline_comment_after_pattern_leaves_no_owner(self) -> None:
        rule = parse_codeowners("*.js #no owner here\n")[0]
        self.assertEqual(rule.owners, ())
        self.assertEqual(rule.invalid_owners, ())
        self.assertEqual(owners_for("*.js #no owner here\n", "a.js"), ())

    def test_escaped_hash_is_a_pattern_not_a_comment(self) -> None:
        rule = parse_codeowners("\\#literal @ops\n")[0]
        self.assertEqual(rule.pattern, "#literal")
        self.assertEqual(rule.owners, ("@ops",))

    def test_duplicate_owner_is_kept_once(self) -> None:
        rule = parse_codeowners("* @a @a\n")[0]
        self.assertEqual(rule.owners, ("@a",))

    def test_duplicate_owner_counts_each_file_once(self) -> None:
        audit = audit_codeowners("* @a @a\n", ["x.txt", "y.txt"])
        self.assertEqual(audit.owner_counts, (("@a", 2),))


class TestPrecedenceAndMatching(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/*.py @src\n"
        self.assertEqual(owners_for(content, "src/a.py"), ("@src",))
        self.assertEqual(owners_for(content, "b.py"), ("@py",))
        self.assertEqual(owners_for(content, "README.md"), ("@everyone",))

    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build", "build/out.txt"))
        self.assertTrue(pattern_matches("build", "a/b/build/out.txt"))
        self.assertTrue(pattern_matches("*.md", "docs/deep/readme.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/out.txt"))
        self.assertFalse(pattern_matches("/build", "a/build/out.txt"))
        self.assertFalse(pattern_matches("docs/*.md", "other/docs/a.md"))

    def test_slash_in_middle_anchors_pattern(self) -> None:
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "x/docs/api/index.md"))

    def test_trailing_slash_matches_directory_contents_only(self) -> None:
        self.assertTrue(pattern_matches("logs/", "logs/app/today.txt"))
        self.assertFalse(pattern_matches("logs/", "logs"))
        self.assertFalse(pattern_matches("logs/", "src/logs.txt"))

    def test_single_star_does_not_cross_directories(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/build/troubleshooting.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(pattern_matches("apps/**", "apps/x/y/z.txt"))
        self.assertTrue(pattern_matches("a/**/b", "a/x/y/b/c.txt"))
        self.assertFalse(pattern_matches("a/**/b", "a/x/c.txt"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file12.txt"))

    def test_directory_pattern_owns_nested_files(self) -> None:
        content = "/src/ @src\n/src/gen/ @gen\n"
        self.assertEqual(owners_for(content, "src/app/main.py"), ("@src",))
        self.assertEqual(owners_for(content, "src/gen/out.py"), ("@gen",))

    def test_path_is_normalized_before_matching(self) -> None:
        self.assertEqual(normalize_path("./a//b/"), "a/b")
        self.assertEqual(owners_for("/a/ @x\n", "./a/b.txt"), ("@x",))

    def test_rule_with_no_owners_makes_path_unowned(self) -> None:
        content = "* @team\ngenerated/ \n"
        self.assertEqual(owners_for(content, "generated/x.py"), ())
        self.assertEqual(owners_for(content, "src/x.py"), ("@team",))


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@user", "@my-user", "@org/team-name", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_handles(self) -> None:
        for token in ("@", "user", "@-bad", "@bad-", "@org/", "@a/b/c", "no@tld"):
            self.assertFalse(is_valid_owner(token), token)

    def test_invalid_owner_is_reported_by_audit(self) -> None:
        audit = audit_codeowners("*.md @docs bad\n", ["a.md"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])
        self.assertEqual(audit.issues[0].line, 1)
        self.assertIn("bad", audit.issues[0].message)

    def test_rule_with_invalid_owner_is_skipped_when_resolving(self) -> None:
        content = "* @team\n*.md @docs not-a-handle\n"
        self.assertEqual(owners_for(content, "a.md"), ("@team",))

    def test_inline_comment_never_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())


class TestDeadRules(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported(self) -> None:
        audit = audit_codeowners("*.py @early\n* @late\n", ["a.py", "b.py"])
        shadowed = [i for i in audit.issues if i.kind == "shadowed"]
        self.assertEqual([i.line for i in shadowed], [1])

    def test_partially_shadowed_rule_is_not_reported(self) -> None:
        audit = audit_codeowners("*.py @py\na.py @override\n", ["a.py", "b.py"])
        self.assertFalse(any(i.kind == "shadowed" for i in audit.issues))

    def test_rule_matching_no_tracked_path_is_reported(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual([(i.kind, i.line) for i in audit.issues], [("no-match", 1)])

    def test_later_rule_for_same_path_makes_earlier_dead(self) -> None:
        audit = audit_codeowners("/a/ @x\n/a/ @y\n", ["a/f"])
        self.assertEqual([(i.kind, i.line) for i in audit.issues], [("shadowed", 1)])
        self.assertEqual(audit.owner_counts, (("@y", 1),))


class TestAuditCoverage(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "README.md", "src/b.txt"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("README.md", "src/b.txt"))
        self.assertFalse(audit.ok)

    def test_no_tracked_paths_is_full_coverage(self) -> None:
        audit = audit_codeowners("* @all\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.unowned, ())

    def test_per_owner_counts_are_deterministic_and_sorted(self) -> None:
        content = "* @zed\n*.py @alpha @beta\n*.md @alpha\n"
        paths = ["c.txt", "b.py", "a.py", "d.md", "b.py"]
        first = audit_codeowners(content, paths)
        second = audit_codeowners(content, list(reversed(paths)))
        self.assertEqual(first.owner_counts, (("@alpha", 3), ("@beta", 2), ("@zed", 1)))
        self.assertEqual(first, second)

    def test_coverage_fraction_and_percentage(self) -> None:
        audit = audit_codeowners("src/ @src\n", ["src/a.py", "src/b.py", "x.txt"])
        self.assertEqual(audit.owned, ("src/a.py", "src/b.py"))
        self.assertEqual(audit.coverage, Fraction(2, 3))
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_fully_owned_repository_is_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertTrue(audit.ok)
        self.assertEqual(audit.unowned, ())


if __name__ == "__main__":
    unittest.main()
