import unittest

from repo_ready.codeowners_audit_d25o5_184 import (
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
    def test_skips_comments_and_keeps_line_numbers(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\n  # indented comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(5, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(6, "\\#notes", ("@me",)),
                OwnerRule(7, "/empty", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_handle_validation(self) -> None:
        for token in ("@alice", "@org/team-a", "dev@example.com", "@a" + "b" * 38):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@a" + "b" * 39, "@a--b", "x@y"):
            self.assertFalse(is_valid_owner(token), token)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))

    def test_precedence_follows_file_order_not_specificity(self) -> None:
        content = "/src/ @src\n* @default\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@default",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @build\nMakefile @make\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "a/b/Makefile"), ("@make",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        for pattern in ("/build/", "app/build/"):
            content = f"{pattern} @build\n"
            self.assertTrue(parse_codeowners(content)[0].anchored)
            root = pattern.strip("/")
            self.assertEqual(owners_of(content, f"{root}/out.o"), ("@build",))
            self.assertEqual(owners_of(content, f"x/{root}/out.o"), ())
        self.assertFalse(parse_codeowners("build/ @b\n")[0].anchored)

    def test_directory_pattern_owns_nested_files(self) -> None:
        self.assertEqual(owners_of("/docs @d\n", "docs/a/b.md"), ("@d",))
        self.assertEqual(owners_of("docs/ @d\n", "docs"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("*.md @d\n", "a/b/c.md"), ("@d",))
        self.assertEqual(owners_of("/src/*.p? @p\n", "src/x.py"), ("@p",))
        self.assertEqual(owners_of("/src/*.p? @p\n", "src/x.pyc"), ())
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x.log"), ("@l",))
        self.assertEqual(owners_of("/a/**/z.txt @z\n", "a/z.txt"), ("@z",))
        self.assertEqual(owners_of("/a/**/z.txt @z\n", "a/b/c/z.txt"), ("@z",))
        self.assertEqual(owners_of("/a/** @a\n", "a/b/c"), ("@a",))

    def test_rule_without_owners_unassigns(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "*.py @py\n"  # 1: shadowed by line 3 for every .py file
        "/docs/ @docs\n"  # 2: shadowed by line 4
        "* @all\n"  # 3
        "/docs/ @docs @org/w\n"  # 4
        "/scripts/ nobody\n"  # 5: invalid owner
        "/ghost/ @ghost\n"  # 6: matches nothing
        "/vendor/\n"  # 7: explicitly unowned
    )
    FILES = [
        "src/app.py",
        "docs/index.md",
        "docs/guide.md",
        "README.md",
        "vendor/x.c",
        "./README.md",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_effective_owners_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "README.md": ("@all",),
                "docs/guide.md": ("@docs", "@org/w"),
                "docs/index.md": ("@docs", "@org/w"),
                "src/app.py": ("@all",),
                "vendor/x.c": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("vendor/x.c",))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[0], (3,)),
                DeadRule(rules[1], (4,)),
                DeadRule(rules[5], ()),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(5, "/scripts/", "nobody"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_file_counts,
            (("@all", 2), ("@docs", 2), ("@org/w", 2)),
        )
        self.assertEqual(self.report.coverage_percent, 80.0)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_coverage_rounding_and_empty_list(self) -> None:
        report = audit_coverage("/a/ @a\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(report.unowned, ("b/1", "c/1"))
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100.0)

    def test_everything_unowned_without_rules(self) -> None:
        report = audit_coverage("# only comments\n", ["a", "b/c"])
        self.assertEqual(report.unowned, ("a", "b/c"))
        self.assertEqual(report.owner_file_counts, ())
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
