import unittest

from repo_ready.codeowners_audit_d25o2_033 import (
    SHADOWED,
    UNMATCHED,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# heading\n\n*.py @py-team  # trailing note\n")
        self.assertEqual(rules, (OwnerRule(3, "*.py", ("@py-team",)),))

    def test_escaped_hash_is_a_pattern(self) -> None:
        rules = parse_codeowners("\\#notes @scribe\n")
        self.assertEqual(rules[0].pattern, "#notes")
        self.assertTrue(rules[0].matches("#notes"))

    def test_pattern_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n")[0].owners, ())


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        rule = OwnerRule(1, "build", ("@a",))
        self.assertTrue(rule.matches("build/out.txt"))
        self.assertTrue(rule.matches("pkg/build/out.txt"))

    def test_leading_slash_anchors_to_root(self) -> None:
        rule = OwnerRule(1, "/build", ("@a",))
        self.assertTrue(rule.matches("build/out.txt"))
        self.assertFalse(rule.matches("pkg/build/out.txt"))

    def test_inner_slash_anchors_to_root(self) -> None:
        rule = OwnerRule(1, "docs/api", ("@a",))
        self.assertTrue(rule.matches("docs/api/index.md"))
        self.assertFalse(rule.matches("site/docs/api/index.md"))

    def test_trailing_slash_matches_directory_contents_only(self) -> None:
        rule = OwnerRule(1, "logs/", ("@a",))
        self.assertTrue(rule.matches("app/logs/today.log"))
        self.assertFalse(rule.matches("logs"))

    def test_extension_glob_matches_at_any_depth(self) -> None:
        rule = OwnerRule(1, "*.js", ("@a",))
        self.assertTrue(rule.matches("app.js"))
        self.assertTrue(rule.matches("web/static/app.js"))
        self.assertFalse(rule.matches("app.jsx"))

    def test_single_star_does_not_cross_directories(self) -> None:
        rule = OwnerRule(1, "docs/*", ("@a",))
        self.assertTrue(rule.matches("docs/intro.md"))
        self.assertFalse(rule.matches("docs/guides/setup.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(OwnerRule(1, "**/logs", ("@a",)).matches("a/b/logs/x.log"))
        self.assertTrue(OwnerRule(1, "src/**/test_*.py", ("@a",)).matches("src/test_a.py"))
        self.assertTrue(OwnerRule(1, "src/**/test_*.py", ("@a",)).matches("src/x/y/test_a.py"))
        self.assertTrue(OwnerRule(1, "docs/**", ("@a",)).matches("docs/a/b.md"))
        self.assertFalse(OwnerRule(1, "docs/**", ("@a",)).matches("site/docs/a.md"))

    def test_question_mark_matches_one_character(self) -> None:
        rule = OwnerRule(1, "v?.txt", ("@a",))
        self.assertTrue(rule.matches("v1.txt"))
        self.assertFalse(rule.matches("v10.txt"))


class TestPrecedence(unittest.TestCase):
    CONTENT = "* @everyone\n*.py @py-team\n/src/legacy/ @legacy-team\n"

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(owners_of(self.CONTENT, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(self.CONTENT, "src/app.py"), ("@py-team",))
        self.assertEqual(owners_of(self.CONTENT, "src/legacy/old.py"), ("@legacy-team",))

    def test_order_reversal_changes_owner(self) -> None:
        reversed_content = "/src/legacy/ @legacy-team\n*.py @py-team\n"
        self.assertEqual(owners_of(reversed_content, "src/legacy/old.py"), ("@py-team",))

    def test_later_rule_without_owners_unowns_paths(self) -> None:
        self.assertEqual(owners_of("* @everyone\nvendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @everyone\n*.py @ok bad!handle\n", "a.py"), ("@everyone",))


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for owner in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)

    def test_invalid_handles(self) -> None:
        for owner in ("octocat", "@-bad", "@org/", "@a--b", "user@host"):
            self.assertFalse(is_valid_owner(owner), owner)


class TestAudit(unittest.TestCase):
    def test_reports_unowned_files_and_coverage(self) -> None:
        rules = parse_codeowners("/src/ @core\n*.md @docs\n")
        report = audit_coverage(rules, ["src/a.py", "README.md", "setup.cfg", "tools/run.sh"])
        self.assertEqual(report.unowned, ("setup.cfg", "tools/run.sh"))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        rules = parse_codeowners("* @zed\n*.py @alpha @zed\n")
        files = ["b.py", "a.py", "notes.txt", "./a.py"]
        report = audit_coverage(rules, files)
        self.assertEqual(report.owner_file_counts, (("@alpha", 2), ("@zed", 3)))
        self.assertEqual(
            report.owners_by_path,
            (("a.py", ("@alpha", "@zed")), ("b.py", ("@alpha", "@zed")), ("notes.txt", ("@zed",))),
        )
        self.assertEqual(report, audit_coverage(rules, reversed(files)))

    def test_detects_shadowed_rule(self) -> None:
        rules = parse_codeowners("/docs/ @old\n* @everyone\n")
        report = audit_coverage(rules, ["docs/a.md", "src/b.py"])
        self.assertEqual(len(report.dead_rules), 1)
        dead = report.dead_rules[0]
        self.assertEqual((dead.rule.line, dead.reason, dead.shadowed_by), (1, SHADOWED, (2,)))

    def test_detects_unmatched_rule(self) -> None:
        rules = parse_codeowners("* @everyone\n/ghost/ @nobody\n")
        report = audit_coverage(rules, ["src/b.py"])
        self.assertEqual([(d.rule.line, d.reason) for d in report.dead_rules], [(2, UNMATCHED)])

    def test_partially_overridden_rule_is_live(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py @py\n")
        self.assertEqual(audit_coverage(rules, ["a.py", "b.txt"]).dead_rules, ())

    def test_reports_invalid_owner_handles(self) -> None:
        rules = parse_codeowners("* @ok nope\n*.py @-bad\n")
        report = audit_coverage(rules, ["a.py"])
        self.assertEqual(report.invalid_owners, (InvalidOwner(1, "nope"), InvalidOwner(2, "@-bad")))
        self.assertEqual(report.unowned, ("a.py",))

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage(parse_codeowners("* @a\n"), [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, ())


if __name__ == "__main__":
    unittest.main()
