import unittest

from repo_ready.codeowners_audit_d26o7a_084 import (
    CodeownersRule,
    DeadRule,
    InvalidOwner,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
    resolve_rule,
)


def rule(pattern: str, *owners: str, line: int = 1) -> CodeownersRule:
    return CodeownersRule(line=line, pattern=pattern, owners=owners)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        text = "# header\n\n*.py @py-team  # trailing comment\n  \n/docs/ @org/docs\n"
        rules = parse_codeowners(text)
        self.assertEqual(
            rules,
            [
                CodeownersRule(line=3, pattern="*.py", owners=("@py-team",)),
                CodeownersRule(line=5, pattern="/docs/", owners=("@org/docs",)),
            ],
        )

    def test_escaped_hash_is_a_pattern(self) -> None:
        rules = parse_codeowners("\\#notes.txt @alice\n")
        self.assertEqual(rules[0].pattern, "#notes.txt")
        self.assertTrue(rules[0].matches("#notes.txt"))

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("/vendor/\n")[0].owners, ())


class TestMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        r = rule("build")
        self.assertTrue(r.matches("build/out.o"))
        self.assertTrue(r.matches("src/build/out.o"))
        self.assertFalse(r.matches("rebuild/out.o"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        r = rule("/build")
        self.assertTrue(r.matches("build/out.o"))
        self.assertFalse(r.matches("src/build/out.o"))

    def test_inner_slash_anchors_pattern(self) -> None:
        r = rule("docs/api")
        self.assertTrue(r.matches("docs/api/index.md"))
        self.assertFalse(r.matches("site/docs/api/index.md"))

    def test_directory_prefix(self) -> None:
        r = rule("apps/")
        self.assertTrue(r.matches("apps/web/main.js"))
        self.assertTrue(r.matches("pkg/apps/x.js"))
        self.assertFalse(r.matches("apps"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(rule("*.js").matches("src/deep/a.js"))
        self.assertFalse(rule("*.js").matches("src/a.jsx"))
        self.assertTrue(rule("file?.txt").matches("file1.txt"))
        self.assertFalse(rule("file?.txt").matches("file10.txt"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        r = rule("docs/*")
        self.assertTrue(r.matches("docs/intro.md"))
        self.assertFalse(r.matches("docs/guides/setup.md"))

    def test_double_star(self) -> None:
        self.assertTrue(rule("**/logs").matches("a/b/logs/x.log"))
        self.assertTrue(rule("**/logs").matches("logs/x.log"))
        self.assertTrue(rule("src/**/test_*.py").matches("src/test_a.py"))
        self.assertTrue(rule("src/**/test_*.py").matches("src/x/y/test_a.py"))
        self.assertTrue(rule("lib/**").matches("lib/a/b.c"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @python\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@default",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@python",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @python\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@python",))
        self.assertEqual(resolve_rule(rules, "src/legacy/old.py").line, 2)

    def test_ownerless_rule_unsets_owner(self) -> None:
        rules = parse_codeowners("* @default\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())
        self.assertIsNone(resolve_rule(rules[1:], "main.c"))


class TestOwnerValidation(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for owner in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@bad--name", "@org/", "not-an-email@", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(owner), owner)


class TestAudit(unittest.TestCase):
    TEXT = (
        "# global fallback, fully shadowed below\n"
        "* @nobody\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/ui/ @frontend bad_handle\n"
        "/missing/ @ghost\n"
        "/* @root-team\n"
        "/scripts/ \n"
    )
    FILES = [
        "README.md",
        "setup.cfg",
        "src/core.py",
        "src/ui/app.tsx",
        "./src/ui/app.tsx",
        "scripts/run.sh",
        "docs/guide.md",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.TEXT, self.FILES)

    def test_effective_owners_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.effective_owners,
            {
                "README.md": ("@root-team",),
                "docs/guide.md": ("@docs",),
                "scripts/run.sh": (),
                "setup.cfg": ("@root-team",),
                "src/core.py": ("@core",),
                "src/ui/app.tsx": ("@frontend",),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("scripts/run.sh",))

    def test_file_with_no_matching_rule_is_unowned(self) -> None:
        report = audit_coverage("/src/ @core\n", ["src/a.py", "tools/b.py"])
        self.assertEqual(report.unowned, ("tools/b.py",))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_dead_rules(self) -> None:
        dead = {(d.rule.line, d.reason, d.shadowed_by) for d in self.report.dead_rules}
        self.assertEqual(dead, {(2, "shadowed", (3, 4, 5, 7, 8)), (6, "unmatched", ())})
        self.assertIsInstance(self.report.dead_rules[0], DeadRule)

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(5, "bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.report.owner_file_counts.items()),
            [("@core", 1), ("@docs", 1), ("@frontend", 1), ("@root-team", 2)],
        )
        self.assertEqual(self.report.total_files, 6)
        self.assertEqual(self.report.owned_files, 5)
        self.assertEqual(self.report.coverage_percent, 83.33)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.TEXT, reversed(self.FILES)), self.report)

    def test_accepts_parsed_rules_and_empty_file_list(self) -> None:
        report = audit_coverage(parse_codeowners(self.TEXT), [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})
        self.assertEqual(len(report.dead_rules), 7)


if __name__ == "__main__":
    unittest.main()
