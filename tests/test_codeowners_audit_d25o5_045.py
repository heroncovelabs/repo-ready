import unittest

from repo_ready.codeowners_audit_d25o5_045 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    effective_rule,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(text), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing comment\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@a--b", "dev@localhost"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    TEXT = "* @default\n*.js @js\n/web/ @web\n/web/legacy.js @legacy\n"

    def test_last_match_wins(self) -> None:
        self.assertEqual(owners_of(self.TEXT, "README.md"), ("@default",))
        self.assertEqual(owners_of(self.TEXT, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(self.TEXT, "web/app.js"), ("@web",))
        self.assertEqual(owners_of(self.TEXT, "web/legacy.js"), ("@legacy",))

    def test_order_matters(self) -> None:
        reversed_text = "/web/ @web\n*.js @js\n"
        self.assertEqual(owners_of(reversed_text, "web/app.js"), ("@js",))

    def test_effective_rule_reports_line(self) -> None:
        rule = effective_rule(parse_codeowners(self.TEXT), "web/index.html")
        self.assertIsNotNone(rule)
        self.assertEqual(rule.line, 3)

    def test_empty_owner_list_unowns_paths(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "pkg/build/out.o"), ("@b",))
        self.assertEqual(owners_of("Makefile @m\n", "a/b/Makefile"), ("@m",))

    def test_anchored_patterns_match_only_at_root(self) -> None:
        self.assertEqual(owners_of("/build/ @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build/ @b\n", "pkg/build/out.o"), ())
        self.assertEqual(owners_of("src/build @b\n", "pkg/src/build/x"), ())
        self.assertEqual(owners_of("src/build @b\n", "src/build/x"), ("@b",))

    def test_trailing_slash_requires_directory(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())
        self.assertEqual(owners_of("logs @l\n", "logs"), ("@l",))

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("*.md @d\n", "docs/guide/intro.md"), ("@d",))
        self.assertEqual(owners_of("file?.txt @f\n", "file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "file10.txt"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("docs/**/*.md @d\n", "docs/a/b/c.md"), ("@d",))
        self.assertEqual(owners_of("docs/**/*.md @d\n", "docs/c.md"), ("@d",))
        self.assertEqual(owners_of("docs/** @d\n", "docs/a/b"), ("@d",))

    def test_paths_are_normalized(self) -> None:
        self.assertEqual(owners_of("/src/ @s\n", "./src/a.py"), ("@s",))


class TestAudit(unittest.TestCase):
    TEXT = (
        "*.py @py @shared\n"
        "/docs/ @docs\n"
        "/docs/api/ @api\n"
        "*.rs @rust\n"
        "/scripts/ not-a-handle\n"
        "/docs/ @docs-new @shared\n"
    )
    FILES = [
        "app/main.py",
        "lib/util.py",
        "docs/index.md",
        "docs/api/ref.md",
        "scripts/run.sh",
        "README.md",
    ]

    def setUp(self) -> None:
        self.report = audit_codeowners(self.TEXT, self.FILES)

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("README.md", "scripts/run.sh"))

    def test_assignments_are_sorted(self) -> None:
        self.assertEqual(
            self.report.assignments,
            (
                ("README.md", ()),
                ("app/main.py", ("@py", "@shared")),
                ("docs/api/ref.md", ("@docs-new", "@shared")),
                ("docs/index.md", ("@docs-new", "@shared")),
                ("lib/util.py", ("@py", "@shared")),
                ("scripts/run.sh", ()),
            ),
        )

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.TEXT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[1], (6,)),
                DeadRule(rules[2], (6,)),
                DeadRule(rules[3], ()),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(5, "not-a-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_file_counts,
            (("@shared", 4), ("@docs-new", 2), ("@py", 2)),
        )
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_deterministic_regardless_of_input_order(self) -> None:
        shuffled = audit_codeowners(self.TEXT, reversed(self.FILES + ["README.md"]))
        self.assertEqual(shuffled, self.report)

    def test_empty_inputs(self) -> None:
        report = audit_codeowners("", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(audit_codeowners("", ["a.txt"]).coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
