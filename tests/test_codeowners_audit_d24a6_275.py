import unittest

from repo_ready.codeowners_audit_d24a6_275 import (
    CodeownersRule,
    DeadRule,
    InvalidOwner,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\n  \n")
        self.assertEqual(rules, [CodeownersRule(3, "*.py", ("@py",))])

    def test_escaped_hash_is_literal(self) -> None:
        rules = parse_codeowners("\\#notes.md @docs\n")
        self.assertEqual(rules[0].pattern, "#notes.md")
        self.assertTrue(rules[0].matches("#notes.md"))

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n")[0].owners, ())


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_earlier_rule_loses_to_later_broader_rule(self) -> None:
        content = "*.py @py\n* @all\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@all",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "docs/ @docs\nbuild @ops\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@ops",))
        self.assertEqual(owners_of(content, "pkg/build"), ("@ops",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @ops\napps/web @web\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@ops",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())
        self.assertEqual(owners_of(content, "apps/web/index.ts"), ("@web",))
        self.assertEqual(owners_of(content, "x/apps/web/index.ts"), ())

    def test_trailing_slash_needs_directory(self) -> None:
        self.assertEqual(owners_of("logs/ @ops\n", "logs"), ())
        self.assertEqual(owners_of("logs/ @ops\n", "logs/a.txt"), ("@ops",))

    def test_single_star_does_not_cross_directories(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/guide/a.md"), ())

    def test_double_star_and_question_mark(self) -> None:
        content = "src/**/test_?.py @qa\n"
        self.assertEqual(owners_of(content, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/x/y/test_b.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/test_ab.py"), ())

    def test_invalid_owners_are_ignored(self) -> None:
        self.assertEqual(owners_of("* @ok not-a-handle\n", "a.txt"), ("@ok",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@bad-", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.md @docs\n"
        "/src/ @core @org/backend\n"
        "/src/legacy/ @legacy\n"
        "*.js @web\n"
        "/src/ @core\n"
        "/missing/ @ghost bad_handle\n"
    )
    FILES = [
        "src/z.py",
        "README.md",
        "src/legacy/old.py",
        "tools/run.sh",
        "./src/a.py",
    ]

    def setUp(self) -> None:
        self.report = audit_codeowners(self.CONTENT, self.FILES)

    def test_owners_by_path_is_sorted_and_normalized(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "README.md": ("@docs",),
                "src/a.py": ("@core",),
                "src/legacy/old.py": ("@core",),
                "src/z.py": ("@core",),
                "tools/run.sh": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("tools/run.sh",))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[1], "shadowed"),
                DeadRule(rules[2], "shadowed"),
                DeadRule(rules[3], "no-match"),
                DeadRule(rules[5], "no-match"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(7, "bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_file_counts, {"@core": 3, "@docs": 1})
        self.assertEqual(list(self.report.owner_file_counts), ["@core", "@docs"])
        self.assertEqual(self.report.coverage_percent, 80.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_codeowners(self.CONTENT, reversed(self.FILES)), self.report)

    def test_rule_without_valid_owners_leaves_files_unowned(self) -> None:
        report = audit_codeowners("* @all\n/gen/\n", ["gen/a.c", "b.c", "c.c"])
        self.assertEqual(report.unowned, ("gen/a.c",))
        self.assertEqual(report.coverage_percent, 66.67)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_codeowners("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules[0].reason, "no-match")


if __name__ == "__main__":
    unittest.main()
