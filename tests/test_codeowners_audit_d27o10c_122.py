import unittest

from repo_ready.codeowners_audit_d27o10c_122 import (
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_comments_blank_lines_and_escapes(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py-team\n\\#notes @me\n")
        self.assertEqual(
            [(r.line, r.pattern, r.owners) for r in rules],
            [(3, "*.py", ("@py-team",)), (4, "\\#notes", ("@me",))],
        )

    def test_inline_comment_is_neither_owner_nor_invalid(self) -> None:
        # GitHub example: the text after "#" is not an owner at all.
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_without_owners_is_ownerless(self) -> None:
        rules = parse_codeowners("docs/ #no owners here\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())

    def test_hash_inside_token_is_not_a_comment(self) -> None:
        # Only a token that starts with "#" begins an inline comment.
        rules = parse_codeowners("a.py @user#1\n")
        self.assertEqual(rules[0].owners, ("@user#1",))

    def test_valid_owner_forms(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@github/docs-team"))
        self.assertTrue(is_valid_owner("dev@example.com"))

    def test_invalid_owner_handles_are_reported(self) -> None:
        for token in ["octocat", "@", "@-bad", "@a/", "not-an-email", "@" + "a" * 40]:
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/*.py @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "lib/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))

    def test_order_in_file_decides_not_specificity(self) -> None:
        content = "src/app.py @specific\n*.py @general\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@general",))

    def test_rule_with_no_owners_unowns_path(self) -> None:
        content = "* @team\ndocs/\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ())
        self.assertEqual(owners_of(content, "src/a.py"), ("@team",))

    def test_invalid_rule_is_skipped_during_resolution(self) -> None:
        content = "* @team\n*.py not-a-handle\n"
        self.assertEqual(owners_of(content, "a.py"), ("@team",))

    def test_path_with_no_matching_rule_is_unowned(self) -> None:
        self.assertEqual(owners_of("docs/ @docs\n", "src/a.py"), ())


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build.log", "a/b/build.log"))
        self.assertTrue(pattern_matches("build.log", "build.log"))

    def test_slash_in_middle_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("src/app.py", "src/app.py"))
        self.assertFalse(pattern_matches("src/app.py", "vendor/src/app.py"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("/build.log", "build.log"))
        self.assertFalse(pattern_matches("/build.log", "a/build.log"))

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        self.assertTrue(pattern_matches("docs/", "docs/a/b/c.md"))
        self.assertFalse(pattern_matches("docs/", "docs.md"))

    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("logs/", "srv/logs/x.txt"))

    def test_anchored_directory_only_at_root(self) -> None:
        self.assertFalse(pattern_matches("/logs/", "srv/logs/x.txt"))

    def test_star_does_not_cross_directories(self) -> None:
        self.assertTrue(pattern_matches("src/*.py", "src/a.py"))
        self.assertFalse(pattern_matches("src/*.py", "src/deep/a.py"))

    def test_final_star_matches_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/guide.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/build/guide.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(pattern_matches("**/secret.key", "a/b/secret.key"))
        self.assertTrue(pattern_matches("apps/**", "apps/x/y/z.py"))
        self.assertFalse(pattern_matches("apps/**", "other/apps/z.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(pattern_matches("file?.txt", "a/file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "a/file12.txt"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertFalse(pattern_matches("a+b.txt", "aab.txt"))
        self.assertTrue(pattern_matches("a+b.txt", "a+b.txt"))


class TestAuditDeadRules(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported_dead(self) -> None:
        content = "*.py @early\n*.py @late\n"
        report = audit_coverage(content, ["a.py", "pkg/b.py"])
        dead = [i for i in report.issues if i.kind == "dead-rule"]
        self.assertEqual([i.line for i in dead], [1])
        self.assertEqual(dead[0].shadowed_by, (2,))

    def test_partially_shadowed_rule_is_live(self) -> None:
        content = "*.py @early\n/a.py @late\n"
        report = audit_coverage(content, ["a.py", "b.py"])
        self.assertEqual([i for i in report.issues if i.kind == "dead-rule"], [])

    def test_rule_matching_no_tracked_path_is_dead(self) -> None:
        report = audit_coverage("*.rs @rust\n", ["a.py"])
        self.assertEqual(len(report.issues), 1)
        self.assertEqual(report.issues[0].kind, "dead-rule")
        self.assertEqual(report.issues[0].shadowed_by, ())
        self.assertIn("matches no tracked path", report.issues[0].message)

    def test_invalid_owner_rule_reported_not_as_dead(self) -> None:
        report = audit_coverage("*.py bad-handle\n", ["a.py"])
        self.assertEqual([i.kind for i in report.issues], ["invalid-owner"])
        self.assertEqual(report.issues[0].line, 1)

    def test_shadowed_by_invalid_rule_is_still_live(self) -> None:
        # The later invalid rule is skipped, so the earlier valid rule still wins.
        report = audit_coverage("*.py @ok\n*.py bad-handle\n", ["a.py"])
        kinds = sorted(i.kind for i in report.issues)
        self.assertEqual(kinds, ["invalid-owner"])
        self.assertEqual(report.owned, ("a.py",))


class TestAuditUnowned(unittest.TestCase):
    def test_unowned_files_are_listed_sorted(self) -> None:
        content = "src/ @src\n"
        report = audit_coverage(content, ["src/b.py", "README.md", "src/a.py", "docs/x.md"])
        self.assertEqual(report.owned, ("src/a.py", "src/b.py"))
        self.assertEqual(report.unowned, ("README.md", "docs/x.md"))
        self.assertFalse(report.ok)

    def test_ownerless_rule_leaves_files_unowned(self) -> None:
        report = audit_coverage("* @team\ndocs/\n", ["docs/a.md", "a.py"])
        self.assertEqual(report.unowned, ("docs/a.md",))
        self.assertEqual(report.owned, ("a.py",))

    def test_duplicate_paths_counted_once(self) -> None:
        report = audit_coverage("* @team\n", ["a.py", "./a.py", "a.py"])
        self.assertEqual(report.total, 1)

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_coverage("* @team\n", ["/etc/passwd"])


class TestOwnerCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_deterministic(self) -> None:
        content = "* @zeta\n*.py @alpha @beta\n"
        report = audit_coverage(content, ["a.py", "b.py", "c.md"])
        self.assertEqual(list(report.owner_counts), ["@alpha", "@beta", "@zeta"])
        self.assertEqual(report.owner_counts, {"@alpha": 2, "@beta": 2, "@zeta": 1})

    def test_unowned_paths_not_counted_for_owners(self) -> None:
        report = audit_coverage("docs/ @docs\n", ["docs/a.md", "a.py"])
        self.assertEqual(report.owner_counts, {"@docs": 1})

    def test_coverage_percentage(self) -> None:
        report = audit_coverage("*.py @team\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        report = audit_coverage("*.py @team\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_repository_is_fully_covered(self) -> None:
        report = audit_coverage("", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertTrue(report.ok)


if __name__ == "__main__":
    unittest.main()
