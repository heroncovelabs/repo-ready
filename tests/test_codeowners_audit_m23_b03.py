import unittest

from repo_ready.codeowners_audit_m23_b03 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(text), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/orphan\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/orphan", ()),
            ),
        )

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@my-org/web.team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "dev@local"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(text, "README.md"), ("@default",))
        self.assertEqual(owners_of(text, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(text, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n* @default\n", "web/app.js"), ("@default",))

    def test_ownerless_rule_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @default\n*.md not-a-handle\n", "a.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("build/ @b\n", "src/build/out.o"), ("@b",))
        self.assertEqual(owners_of("*.go @go\n", "cmd/tool/main.go"), ("@go",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertEqual(owners_of("/build/ @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build/ @b\n", "src/build/out.o"), ())
        self.assertEqual(owners_of("docs/api @d\n", "docs/api/index.md"), ("@d",))
        self.assertEqual(owners_of("docs/api @d\n", "x/docs/api/index.md"), ())

    def test_directory_prefix_requires_directory(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())
        self.assertEqual(owners_of("logs @l\n", "logs"), ("@l",))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())

    def test_globstar_and_question_mark(self) -> None:
        self.assertEqual(owners_of("**/tests/ @t\n", "a/b/tests/x.py"), ("@t",))
        self.assertEqual(owners_of("/src/** @s\n", "src/a/b.c"), ("@s",))
        self.assertEqual(owners_of("v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("v?.txt @v\n", "v10.txt"), ())

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestAudit(unittest.TestCase):
    TEXT = (
        "*.md @docs\n"  # 1: shadowed by line 4 for every .md file
        "/tools/ @ops\n"  # 2: matches nothing
        "*.py @py @alice\n"  # 3
        "* @docs\n"  # 4
        "*.py @py\n"  # 5
        "/src/ @src bad handle\n"  # 6: invalid owners
        "/vendor/\n"  # 7: unowned
    )
    PATHS = ["README.md", "src/app.py", "docs/guide.md", "vendor/lib.c", "src/app.py"]

    def test_resolves_owners_and_unowned(self) -> None:
        report = audit_coverage(self.TEXT, self.PATHS)
        self.assertEqual(
            report.owners,
            {
                "README.md": ("@docs",),
                "docs/guide.md": ("@docs",),
                "src/app.py": ("@py",),
                "vendor/lib.c": (),
            },
        )
        self.assertEqual(report.unowned, ("vendor/lib.c",))

    def test_reports_dead_rules(self) -> None:
        report = audit_coverage(self.TEXT, self.PATHS)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.md", "shadowed", (4,)),
                DeadRule(2, "/tools/", "unmatched"),
                DeadRule(3, "*.py", "shadowed", (5,)),
            ),
        )

    def test_reports_invalid_owner_handles(self) -> None:
        report = audit_coverage(self.TEXT, self.PATHS)
        self.assertEqual(
            report.invalid_owners, (InvalidOwner(6, "bad"), InvalidOwner(6, "handle"))
        )

    def test_owner_counts_and_coverage_are_deterministic(self) -> None:
        report = audit_coverage(self.TEXT, self.PATHS)
        self.assertEqual(report.owner_file_counts, (("@docs", 2), ("@py", 1)))
        self.assertEqual(report.coverage_percent, 75.0)
        self.assertEqual(audit_coverage(self.TEXT, reversed(self.PATHS)), report)

    def test_counts_tie_break_by_owner_name(self) -> None:
        report = audit_coverage("* @zed @amy\n", ["a", "b"])
        self.assertEqual(report.owner_file_counts, (("@amy", 2), ("@zed", 2)))

    def test_coverage_rounds_and_handles_empty_input(self) -> None:
        report = audit_coverage("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(report.unowned, ("b", "c"))
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
