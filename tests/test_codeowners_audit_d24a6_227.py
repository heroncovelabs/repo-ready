import unittest

from repo_ready.codeowners_audit_d24a6_227 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit,
    effective_rule,
    is_valid_owner,
    parse_codeowners,
)


def _owners(text: str, path: str) -> tuple[str, ...]:
    rule = effective_rule(parse_codeowners(text), path)
    return rule.owners if rule is not None else ()


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        text = "# header\n\n*.py @py-team # inline\n\\#notes.md @docs\n/build/\n"
        self.assertEqual(
            parse_codeowners(text),
            (
                Rule(line=3, pattern="*.py", owners=("@py-team",)),
                Rule(line=4, pattern="#notes.md", owners=("@docs",)),
                Rule(line=5, pattern="/build/", owners=()),
            ),
        )

    def test_owner_handle_validation(self) -> None:
        for owner in ("@alice", "@acme/web-team", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@acme/", "@a--b", "not-an-email@"):
            self.assertFalse(is_valid_owner(owner), owner)


class MatchingTests(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @all\n*.js @js\n/web/ @web\n"
        self.assertEqual(_owners(text, "web/app.js"), ("@web",))
        self.assertEqual(_owners(text, "lib/app.js"), ("@js",))
        self.assertEqual(_owners(text, "README.md"), ("@all",))

    def test_earlier_specific_rule_loses_to_later_general_rule(self) -> None:
        self.assertEqual(_owners("/web/ @web\n* @all\n", "web/app.js"), ("@all",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("docs @docs\n")
        self.assertTrue(rules[0].matches("docs/index.md"))
        self.assertTrue(rules[0].matches("pkg/docs/index.md"))
        self.assertFalse(rules[0].matches("documents/index.md"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        for pattern in ("/docs/ @docs", "src/docs @docs"):
            rule = parse_codeowners(pattern)[0]
            root = pattern.split()[0].strip("/")
            self.assertTrue(rule.matches(f"{root}/index.md"), pattern)
            self.assertFalse(rule.matches(f"pkg/{root}/index.md"), pattern)

    def test_trailing_slash_matches_directories_only(self) -> None:
        rule = parse_codeowners("build/ @ops\n")[0]
        self.assertTrue(rule.matches("build/out.bin"))
        self.assertTrue(rule.matches("app/build/out.bin"))
        self.assertFalse(rule.matches("build"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        rule = parse_codeowners("docs/* @docs\n")[0]
        self.assertTrue(rule.matches("docs/guide.md"))
        self.assertFalse(rule.matches("docs/api/guide.md"))

    def test_glob_wildcards(self) -> None:
        rules = parse_codeowners("**/logs @ops\nsrc/**/test_?.py @qa\n*.md @docs\n")
        self.assertTrue(rules[0].matches("logs/a.log"))
        self.assertTrue(rules[0].matches("x/y/logs/a.log"))
        self.assertTrue(rules[1].matches("src/test_a.py"))
        self.assertTrue(rules[1].matches("src/a/b/test_b.py"))
        self.assertFalse(rules[1].matches("src/test_ab.py"))
        self.assertTrue(rules[2].matches("a/b/README.md"))
        self.assertFalse(rules[2].matches("README.mdx"))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        self.assertEqual(_owners("* @all\n*.py bogus\n", "a.py"), ("@all",))


class AuditTests(unittest.TestCase):
    def test_reports_unowned_paths_and_coverage(self) -> None:
        rules = parse_codeowners("/src/ @core\n/src/vendor/\n")
        report = audit(rules, ["src/a.py", "./src/vendor/lib.py", "README.md", "src/a.py"])
        self.assertEqual(
            report.owners_by_path,
            {"README.md": (), "src/a.py": ("@core",), "src/vendor/lib.py": ()},
        )
        self.assertEqual(report.unowned, ("README.md", "src/vendor/lib.py"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_detects_shadowed_and_unmatched_dead_rules(self) -> None:
        rules = parse_codeowners("*.py @py\n/docs/ @docs\n* @all\n/lib/ @lib\n")
        report = audit(rules, ["a.py", "lib/b.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rule=rules[0], reason="shadowed", shadowed_by=(3, 4)),
                DeadRule(rule=rules[1], reason="unmatched"),
            ),
        )

    def test_reports_invalid_owner_handles(self) -> None:
        rules = parse_codeowners("* @ok nobody\n*.py @acme/\n")
        report = audit(rules, ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(line=1, owner="nobody"), InvalidOwner(line=2, owner="@acme/")),
        )
        self.assertEqual(report.unowned, ("a.py",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        rules = parse_codeowners("* @b @a\n*.md @docs\n/docs/ @docs\n")
        files = ["docs/x.txt", "c.md", "a.py", "b.py"]
        report = audit(rules, files)
        self.assertEqual(report.owner_file_counts, (("@a", 2), ("@b", 2), ("@docs", 2)))
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(audit(rules, reversed(files)), report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit(parse_codeowners("* @all\n"), [])
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
