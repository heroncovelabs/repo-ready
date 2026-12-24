import unittest

from repo_ready.codeowners_audit_m23_b03 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    effective_owners,
    is_valid_owner,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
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

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_reversed_changes_winner(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n*.py @py\n", "src/app.py"), ("@py",))

    def test_later_rule_without_owners_unassigns(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py @bad_handle\n", "a.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("build @b\n", "pkg/build/out.o"), ("@b",))

    def test_anchored_name_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/build @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build @b\n", "pkg/build/out.o"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        self.assertEqual(owners_of("docs/api @d\n", "docs/api/x.md"), ("@d",))
        self.assertEqual(owners_of("docs/api @d\n", "site/docs/api/x.md"), ())

    def test_directory_prefix_requires_directory(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "app/logs/today.txt"), ("@l",))
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())

    def test_star_does_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/b.md"), ())
        self.assertEqual(owners_of("*.md @d\n", "deep/dir/c.md"), ("@d",))

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/tests @t\n", "a/b/tests/x.py"), ("@t",))
        self.assertEqual(owners_of("docs/** @d\n", "docs/a/b/c.md"), ("@d",))
        self.assertEqual(owners_of("src/**/gen.py @g\n", "src/gen.py"), ("@g",))
        self.assertEqual(owners_of("src/**/gen.py @g\n", "src/a/b/gen.py"), ("@g",))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertEqual(owners_of("file?.txt @q\n", "file1.txt"), ("@q",))
        self.assertEqual(owners_of("file?.txt @q\n", "file10.txt"), ())


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("octocat", "@bad_name", "@-lead", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global\n"
        "* @all\n"
        "/docs/old/ @legacy\n"
        "/docs/ @docs\n"
        "*.py @py @all\n"
        "/missing/ @ghost\n"
        "/scripts/ not_a_handle\n"
        "/vendor/\n"
    )
    PATHS = [
        "README.md",
        "docs/old/a.md",
        "docs/guide.md",
        "src/app.py",
        "vendor/lib.c",
        "scripts/run.sh",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.audit = audit_ownership(self.CONTENT, self.PATHS)

    def test_files_resolved_and_deduplicated(self) -> None:
        self.assertEqual(
            self.audit.files,
            {
                "README.md": ("@all",),
                "docs/guide.md": ("@docs",),
                "docs/old/a.md": ("@docs",),
                "scripts/run.sh": ("@all",),
                "src/app.py": ("@py", "@all"),
                "vendor/lib.c": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.audit.unowned, ("vendor/lib.c",))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.audit.dead_rules,
            (
                DeadRule(3, "/docs/old/", "shadowed", (4,)),
                DeadRule(6, "/missing/", "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(7, "not_a_handle"),))

    def test_owner_counts_sorted(self) -> None:
        self.assertEqual(self.audit.owner_counts, {"@all": 3, "@docs": 2, "@py": 1})
        self.assertEqual(list(self.audit.owner_counts), ["@all", "@docs", "@py"])

    def test_coverage_percent(self) -> None:
        self.assertEqual(self.audit.coverage_percent, 83.33)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_ownership(self.CONTENT, reversed(self.PATHS)), self.audit)

    def test_all_unowned_without_rules(self) -> None:
        audit = audit_ownership("# nothing yet\n", ["a.txt", "b/c.txt"])
        self.assertEqual(audit.unowned, ("a.txt", "b/c.txt"))
        self.assertEqual(audit.coverage_percent, 0.0)
        self.assertEqual(audit.owner_counts, {})

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_ownership("* @all\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
