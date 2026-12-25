import unittest

from repo_ready.codeowners_audit_d25o1_165 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(text), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# heading\n\n*.py @py  # trailing comment\ndocs/ @org/docs dev@example.com\n"
        )
        self.assertEqual(
            rules,
            (
                Rule(3, "*.py", ("@py",)),
                Rule(4, "docs/", ("@org/docs", "dev@example.com")),
            ),
        )

    def test_owner_handles(self) -> None:
        for handle in ("@alice", "@my-org/web_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @all\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(text, "README.md"), ("@all",))
        self.assertEqual(owners_of(text, "web/app.js"), ("@js",))
        self.assertEqual(owners_of(text, "src/app.js"), ("@src",))

    def test_order_reversed_changes_winner(self) -> None:
        text = "/src/ @src\n*.js @js\n"
        self.assertEqual(owners_of(text, "src/app.js"), ("@js",))

    def test_unanchored_matches_at_any_depth(self) -> None:
        text = "build/ @build\n"
        self.assertEqual(owners_of(text, "build/out.txt"), ("@build",))
        self.assertEqual(owners_of(text, "pkg/build/out.txt"), ("@build",))

    def test_anchored_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/build/ @b\n", "build/out.txt"), ("@b",))
        self.assertEqual(owners_of("/build/ @b\n", "pkg/build/out.txt"), ())
        self.assertEqual(owners_of("pkg/build/ @b\n", "pkg/build/out.txt"), ("@b",))
        self.assertEqual(owners_of("pkg/build/ @b\n", "x/pkg/build/out.txt"), ())

    def test_directory_prefix_without_trailing_slash(self) -> None:
        text = "/docs @docs\n"
        self.assertEqual(owners_of(text, "docs/guide/intro.md"), ("@docs",))
        self.assertEqual(owners_of(text, "docsite/index.md"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("logs/ @ops\n", "logs"), ())
        self.assertEqual(owners_of("logs/ @ops\n", "logs/a.log"), ("@ops",))

    def test_single_star_stays_in_one_directory(self) -> None:
        text = "docs/* @docs\n"
        self.assertEqual(owners_of(text, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(text, "docs/sub/a.md"), ())

    def test_double_star_and_question_mark(self) -> None:
        self.assertEqual(owners_of("/a/**/z.txt @x\n", "a/z.txt"), ("@x",))
        self.assertEqual(owners_of("/a/**/z.txt @x\n", "a/b/c/z.txt"), ("@x",))
        self.assertEqual(owners_of("/a/** @x\n", "a/b/c.txt"), ("@x",))
        self.assertEqual(owners_of("file?.txt @x\n", "dir/file1.txt"), ("@x",))
        self.assertEqual(owners_of("file?.txt @x\n", "file10.txt"), ())

    def test_invalid_owners_are_dropped(self) -> None:
        self.assertEqual(owners_of("* @ok not-a-handle\n", "a.txt"), ("@ok",))


class TestAudit(unittest.TestCase):
    TEXT = (
        "# owners\n"
        "* @alice\n"
        "/docs/ @org/docs\n"
        "*.md @bob\n"
        "/legacy/ @carol\n"
        "/docs/ @dave\n"
        "/vendor/ bogus\n"
        "/generated/\n"
    )
    FILES = [
        "README.md",
        "src/main.py",
        "docs/guide.md",
        "docs/api.txt",
        "vendor/lib.c",
        "generated/out.py",
        "src/main.py",
    ]

    def setUp(self) -> None:
        self.audit = audit_codeowners(self.TEXT, self.FILES)

    def test_effective_owners(self) -> None:
        self.assertEqual(
            self.audit.owners,
            {
                "README.md": ("@bob",),
                "docs/api.txt": ("@dave",),
                "docs/guide.md": ("@dave",),
                "src/main.py": ("@alice",),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.audit.unowned, ("generated/out.py", "vendor/lib.c"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.TEXT)
        by_line = {rule.line: rule for rule in rules}
        self.assertEqual(
            self.audit.dead_rules,
            (
                DeadRule(by_line[3], "shadowed", (6,)),
                DeadRule(by_line[5], "no-match"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(7, "bogus"),))

    def test_counts_and_coverage(self) -> None:
        self.assertEqual(self.audit.owner_counts, {"@alice": 1, "@bob": 1, "@dave": 2})
        self.assertEqual(list(self.audit.owner_counts), ["@alice", "@bob", "@dave"])
        self.assertEqual(self.audit.coverage_percent, 66.67)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_codeowners(self.TEXT, reversed(self.FILES)), self.audit)

    def test_empty_inputs(self) -> None:
        audit = audit_codeowners("", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, {})
        self.assertEqual(audit_codeowners("", ["a.txt"]).unowned, ("a.txt",))


if __name__ == "__main__":
    unittest.main()
