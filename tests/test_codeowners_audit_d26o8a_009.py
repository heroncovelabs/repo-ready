import unittest

from repo_ready.codeowners_audit_d26o8a_009 import (
    DeadRule,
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
        rules = parse_codeowners(
            "# leading comment\n\n*.py @py-team  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        content = "build @ops\n"
        self.assertEqual(owners_of(content, "build/out.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "src/build/out.txt"), ("@ops",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        content = "/build @ops\n"
        self.assertEqual(owners_of(content, "build/out.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "src/build/out.txt"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "src/app @dev\n"
        self.assertEqual(owners_of(content, "src/app/main.py"), ("@dev",))
        self.assertEqual(owners_of(content, "lib/src/app/main.py"), ())

    def test_directory_prefix_matches_everything_beneath(self) -> None:
        content = "docs/ @writers\n"
        self.assertEqual(owners_of(content, "docs/a/b/c.md"), ("@writers",))
        self.assertEqual(owners_of(content, "pkg/docs/index.md"), ("@writers",))
        self.assertEqual(owners_of(content, "docs"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @writers\n"
        self.assertEqual(owners_of(content, "docs/index.md"), ("@writers",))
        self.assertEqual(owners_of(content, "docs/guide/intro.md"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("*.js @web\n", "a/b/app.js"), ("@web",))
        self.assertEqual(owners_of("*.js @web\n", "app.jsx"), ())
        self.assertEqual(owners_of("v?.txt @rel\n", "v1.txt"), ("@rel",))
        self.assertEqual(owners_of("v?.txt @rel\n", "v10.txt"), ())
        self.assertEqual(owners_of("**/logs @ops\n", "a/b/logs/x.log"), ("@ops",))
        self.assertEqual(owners_of("/src/**/test_*.py @qa\n", "src/a/b/test_x.py"), ("@qa",))
        self.assertEqual(owners_of("/src/**/test_*.py @qa\n", "src/test_x.py"), ("@qa",))
        self.assertEqual(owners_of("/src/** @dev\n", "src/a/b.py"), ("@dev",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@everyone",))

    def test_rule_without_owners_unassigns(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@everyone",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@", "@-bad", "@bad-", "@a--b", "@org/", "x@y", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# default owners\n"
        "* @everyone\n"
        "*.py @py @everyone\n"
        "/src/ @src\n"
        "/docs/ @writers\n"
        "/docs/ @docs-team\n"
        "*.rs @rust\n"
        "/tools/ @tools bad handle\n"
        "/vendor/\n"
    )
    FILES = [
        "README.md",
        "setup.py",
        "src/app.py",
        "./src/util.py",
        "src/app.py",
        "docs/index.md",
        "tools/run.sh",
        "vendor/lib.c",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_resolves_effective_owners_for_every_file(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "README.md": ("@everyone",),
                "docs/index.md": ("@docs-team",),
                "setup.py": ("@py", "@everyone"),
                "src/app.py": ("@src",),
                "src/util.py": ("@src",),
                "tools/run.sh": ("@everyone",),
                "vendor/lib.c": (),
            },
        )

    def test_detects_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("vendor/lib.c",))

    def test_detects_shadowed_and_unmatched_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        by_line = {rule.line: rule for rule in rules}
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(by_line[5], (6,)),
                DeadRule(by_line[7], ()),
            ),
        )

    def test_reports_invalid_owner_handles(self) -> None:
        self.assertEqual(
            self.report.invalid_owners,
            (InvalidOwner(8, "bad"), InvalidOwner(8, "handle")),
        )

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        expected = {"@docs-team": 1, "@everyone": 3, "@py": 1, "@src": 2}
        self.assertEqual(self.report.owner_counts, expected)
        self.assertEqual(list(self.report.owner_counts), sorted(expected))
        reordered = audit_coverage(self.CONTENT, reversed(self.FILES))
        self.assertEqual(reordered, self.report)

    def test_coverage_percentage(self) -> None:
        self.assertEqual(self.report.total, 7)
        self.assertEqual(self.report.coverage_percent, 85.71)

    def test_empty_inputs(self) -> None:
        empty = audit_coverage("", [])
        self.assertEqual(empty.coverage_percent, 100.0)
        self.assertEqual(audit_coverage("", ["a.txt"]).coverage_percent, 0.0)
        self.assertEqual(audit_coverage("", ["a.txt"]).unowned, ("a.txt",))


if __name__ == "__main__":
    unittest.main()
