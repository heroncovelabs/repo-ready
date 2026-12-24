import unittest

from repo_ready.codeowners_audit_d24a6_103 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(text), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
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

    def test_owner_handles(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "src/build/out.txt"))
        self.assertTrue(match_pattern("*.js", "web/app/main.js"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "src/build/out.txt"))
        self.assertTrue(match_pattern("src/build", "src/build/out.txt"))
        self.assertFalse(match_pattern("src/build", "lib/src/build/out.txt"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/guide/intro.md"))
        self.assertFalse(match_pattern("docs/", "docs"))
        self.assertFalse(match_pattern("docs/", "docsite/index.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("docs/**", "docs/sub/a.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("a/**/z.txt", "a/z.txt"))
        self.assertTrue(match_pattern("a/**/z.txt", "a/b/c/z.txt"))
        self.assertTrue(match_pattern("file?.txt", "dir/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "dir/file12.txt"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/mod.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(text, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(text, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(text, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        text = "/src/legacy/ @legacy\n*.py @py\n* @everyone\n"
        self.assertEqual(owners_of(text, "src/legacy/old.py"), ("@everyone",))

    def test_rule_without_owners_unassigns(self) -> None:
        self.assertEqual(owners_of("* @everyone\n/vendor/\n", "vendor/lib.c"), ())

    def test_line_with_invalid_owner_is_skipped(self) -> None:
        text = "* @everyone\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(text, "app.py"), ("@everyone",))


class TestAudit(unittest.TestCase):
    TEXT = (
        "# ownership\n"
        "/src/ @core\n"
        "*.md @docs @core\n"
        "/src/api/ @api\n"
        "/scripts/ bad_handle\n"
        "/src/*.py @py\n"
        "/vendor/\n"
    )
    PATHS = [
        "src/api/routes.py",
        "./src/main.py",
        "README.md",
        "src/api/README.md",
        "vendor/lib.c",
        "Makefile",
        "src/main.py",
        "scripts/run.sh",
    ]

    def test_owners_and_unowned(self) -> None:
        report = audit_codeowners(self.TEXT, self.PATHS)
        self.assertEqual(
            report.owners,
            {
                "Makefile": (),
                "README.md": ("@docs", "@core"),
                "scripts/run.sh": (),
                "src/api/README.md": ("@api",),
                "src/api/routes.py": ("@api",),
                "src/main.py": ("@py",),
                "vendor/lib.c": (),
            },
        )
        self.assertEqual(report.unowned, ("Makefile", "scripts/run.sh", "vendor/lib.c"))

    def test_dead_rules(self) -> None:
        report = audit_codeowners(self.TEXT, self.PATHS)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(OwnerRule(2, "/src/", ("@core",)), (4, 6)),),
        )

    def test_unmatched_rule_is_not_dead(self) -> None:
        report = audit_codeowners("/missing/ @x\n* @all\n", ["a.txt"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owners(self) -> None:
        report = audit_codeowners(self.TEXT, self.PATHS)
        self.assertEqual(
            report.invalid_owners, (InvalidOwner(5, "/scripts/", "bad_handle"),)
        )

    def test_counts_and_coverage(self) -> None:
        report = audit_codeowners(self.TEXT, self.PATHS)
        self.assertEqual(report.owner_file_counts, {"@api": 2, "@core": 1, "@docs": 1, "@py": 1})
        self.assertEqual(list(report.owner_file_counts), ["@api", "@core", "@docs", "@py"])
        self.assertEqual(report.coverage_percent, 57.14)

    def test_deterministic_regardless_of_input_order(self) -> None:
        first = audit_codeowners(self.TEXT, self.PATHS)
        second = audit_codeowners(self.TEXT, list(reversed(self.PATHS)))
        self.assertEqual(first, second)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_codeowners(self.TEXT, [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
