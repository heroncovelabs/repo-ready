import unittest

from repo_ready.codeowners_audit_m23_a03 import (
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
            "# comment\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later(self) -> None:
        content = "/web/ @web\n*.js @js\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@js",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @default\n*.md not-a-handle\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "a/b/build/out.o"), ("@b",))
        self.assertEqual(owners_of("Makefile @m\n", "src/Makefile"), ("@m",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        content = "/build/ @root\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@root",))
        self.assertEqual(owners_of(content, "src/build/out.o"), ())
        self.assertEqual(owners_of("docs/api @d\n", "x/docs/api/a.md"), ())
        self.assertTrue(OwnerRule(1, "docs/api", ()).anchored)
        self.assertFalse(OwnerRule(1, "docs/", ()).anchored)

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertEqual(owners_of("/apps/ @a\n", "apps/web/src/main.ts"), ("@a",))
        self.assertEqual(owners_of("/apps @a\n", "apps/web/main.ts"), ("@a",))

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "pkg/mod.py"), ("@py",))
        self.assertEqual(owners_of("/docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("/docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x.log"), ("@l",))
        self.assertEqual(owners_of("/src/** @s\n", "src/a/b.c"), ("@s",))
        self.assertEqual(owners_of("file?.txt @f\n", "file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "file10.txt"), ())


class TestAuditCoverage(unittest.TestCase):
    CONTENT = (
        "# defaults\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/legacy/ @old\n"
        "/src/ @platform @core\n"
        "/missing/ @ghost\n"
        "*.cfg bad_handle\n"
    )
    FILES = [
        "src/app.py",
        "./src/legacy/x.py",
        "README.md",
        "setup.cfg",
        "Makefile",
        "src/app.py",
    ]

    def test_assignments_and_unowned_files(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.assignments,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "setup.cfg": (),
                "src/app.py": ("@platform", "@core"),
                "src/legacy/x.py": ("@platform", "@core"),
            },
        )
        self.assertEqual(report.unowned, ("Makefile", "setup.cfg"))

    def test_dead_rules_report_shadowing_and_unmatched(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(OwnerRule(3, "/src/", ("@core",)), (5,)),
                DeadRule(OwnerRule(4, "/src/legacy/", ("@old",)), (5,)),
                DeadRule(OwnerRule(6, "/missing/", ("@ghost",)), ()),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(7, "bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.owner_counts, {"@core": 2, "@docs": 1, "@platform": 2})
        self.assertEqual(list(report.owner_counts), ["@core", "@docs", "@platform"])
        self.assertEqual(report.coverage_percent, 60.0)

    def test_result_is_independent_of_input_order(self) -> None:
        forward = audit_coverage(self.CONTENT, self.FILES)
        backward = audit_coverage(self.CONTENT, reversed(self.FILES))
        self.assertEqual(forward, backward)

    def test_coverage_rounds_and_handles_empty_file_list(self) -> None:
        report = audit_coverage("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
