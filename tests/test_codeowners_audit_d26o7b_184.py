import unittest

from repo_ready.codeowners_audit_d26o7b_184 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
    resolve_rule,
)


def _matches(pattern: str, path: str) -> bool:
    return OwnerRule(line=1, pattern=pattern, owners=("@a",)).matches(path)


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        text = "# header\n\n*.py @py-team  # trailing comment\n  \n/docs/ @org/docs\n"
        rules = parse_codeowners(text)
        self.assertEqual(
            rules,
            [
                OwnerRule(line=3, pattern="*.py", owners=("@py-team",)),
                OwnerRule(line=5, pattern="/docs/", owners=("@org/docs",)),
            ],
        )

    def test_escaped_hash_is_part_of_pattern(self) -> None:
        rules = parse_codeowners("\\#notes.txt @alice\n")
        self.assertEqual(rules[0].pattern, "#notes.txt")
        self.assertTrue(rules[0].matches("#notes.txt"))

    def test_pattern_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n")[0].owners, ())


class MatchTests(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(_matches("build", "build/out.o"))
        self.assertTrue(_matches("build", "src/build/out.o"))
        self.assertTrue(_matches("*.js", "web/app/main.js"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(_matches("/build", "build/out.o"))
        self.assertFalse(_matches("/build", "src/build/out.o"))
        self.assertTrue(_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(_matches("docs/api", "pkg/docs/api/index.md"))

    def test_directory_prefix_matches_only_directories(self) -> None:
        self.assertTrue(_matches("logs/", "logs/app.log"))
        self.assertTrue(_matches("logs/", "srv/logs/deep/app.log"))
        self.assertFalse(_matches("logs/", "logs"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(_matches("docs/*", "docs/intro.md"))
        self.assertFalse(_matches("docs/*", "docs/guide/intro.md"))

    def test_wildcards_do_not_cross_slash_except_double_star(self) -> None:
        self.assertTrue(_matches("src/*.py", "src/a.py"))
        self.assertFalse(_matches("src/*.py", "src/pkg/a.py"))
        self.assertTrue(_matches("src/**/test_?.py", "src/test_a.py"))
        self.assertTrue(_matches("src/**/test_?.py", "src/x/y/test_b.py"))
        self.assertFalse(_matches("src/**/test_?.py", "src/x/test_ab.py"))
        self.assertTrue(_matches("**/fixtures", "a/b/fixtures/data.json"))
        self.assertTrue(_matches("assets/**", "assets/img/logo.png"))


class PrecedenceTests(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @python\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@default",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@python",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @python\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@python",))
        self.assertEqual(resolve_rule(rules, "src/legacy/old.py").line, 2)

    def test_ownerless_rule_unowns_matching_paths(self) -> None:
        rules = parse_codeowners("* @default\n/generated/\n")
        self.assertEqual(resolve_owners(rules, "generated/api.py"), ())

    def test_no_matching_rule(self) -> None:
        self.assertIsNone(resolve_rule(parse_codeowners("*.py @python\n"), "README.md"))


class OwnerHandleTests(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@bad-", "@org/", "@a--b", "nobody@localhost"):
            self.assertFalse(is_valid_owner(handle), handle)


class AuditTests(unittest.TestCase):
    TEXT = (
        "# ownership\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/api/ @api @core\n"
        "/src/api/ @api\n"
        "/missing/ @ghost\n"
        "*.cfg not-a-handle\n"
    )
    FILES = [
        "src/api/routes.py",
        "README.md",
        "src/main.py",
        "scripts/deploy.sh",
        "setup.cfg",
        "src/api/models.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(parse_codeowners(self.TEXT), self.FILES)

    def test_effective_owners_and_unowned(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "README.md": ("@docs",),
                "scripts/deploy.sh": (),
                "setup.cfg": (),
                "src/api/models.py": ("@api",),
                "src/api/routes.py": ("@api",),
                "src/main.py": ("@core",),
            },
        )
        self.assertEqual(self.report.unowned, ("scripts/deploy.sh", "setup.cfg"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.TEXT)
        by_line = {rule.line: rule for rule in rules}
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rule=by_line[4], reason="shadowed", shadowed_by=(5,)),
                DeadRule(rule=by_line[6], reason="no-match"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        dead_lines = {dead.rule.line for dead in self.report.dead_rules}
        self.assertNotIn(3, dead_lines)

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(line=7, handle="not-a-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_file_counts, {"@api": 2, "@core": 1, "@docs": 1})
        self.assertEqual(list(self.report.owner_file_counts), ["@api", "@core", "@docs"])
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_result_is_independent_of_input_order(self) -> None:
        reordered = audit_coverage(parse_codeowners(self.TEXT), reversed(self.FILES))
        self.assertEqual(reordered, self.report)

    def test_empty_file_list(self) -> None:
        report = audit_coverage(parse_codeowners("* @all\n"), [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.dead_rules[0].reason, "no-match")


if __name__ == "__main__":
    unittest.main()
