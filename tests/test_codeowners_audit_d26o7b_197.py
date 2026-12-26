import unittest

from repo_ready.codeowners_audit_d26o7b_197 import (
    InvalidOwner,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class ParseTestCase(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# global owners\n"
            "\n"
            "*.py @py-team  # trailing comment\n"
            "\\#notes.md @writer\n"
            "/empty/\n"
        )
        self.assertEqual(
            [(rule.line, rule.pattern, rule.owners) for rule in rules],
            [(3, "*.py", ("@py-team",)), (4, "\\#notes.md", ("@writer",)), (5, "/empty/", ())],
        )
        self.assertTrue(rules[1].matches("#notes.md"))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@octocat", "@org/team-name", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class MatchingTestCase(unittest.TestCase):
    def owners(self, text: str, path: str) -> tuple[str, ...]:
        return resolve_owners(parse_codeowners(text), path)

    def test_last_match_wins(self) -> None:
        text = "* @everyone\n*.js @js\n/src/ @src\n"
        self.assertEqual(self.owners(text, "README.md"), ("@everyone",))
        self.assertEqual(self.owners(text, "lib/app.js"), ("@js",))
        self.assertEqual(self.owners(text, "src/app.js"), ("@src",))

    def test_earlier_rule_does_not_override_later_one(self) -> None:
        text = "/src/ @src\n* @everyone\n"
        self.assertEqual(self.owners(text, "src/app.js"), ("@everyone",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        text = "build/ @build\n"
        self.assertEqual(self.owners(text, "build/out.txt"), ("@build",))
        self.assertEqual(self.owners(text, "pkg/build/out.txt"), ("@build",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        for text in ("/build/ @build\n", "pkg/build @build\n"):
            root = "build/out.txt" if text.startswith("/") else "pkg/build/out.txt"
            self.assertEqual(self.owners(text, root), ("@build",), text)
            self.assertEqual(self.owners(text, "nested/" + root), (), text)

    def test_directory_prefix_owns_everything_beneath(self) -> None:
        text = "/docs @docs\n"
        self.assertEqual(self.owners(text, "docs/a/b/c.md"), ("@docs",))
        self.assertEqual(self.owners(text, "docsite/index.md"), ())

    def test_glob_wildcards(self) -> None:
        text = "docs/* @shallow\n/lib/**/test_?.py @tests\n/assets/** @assets\n"
        self.assertEqual(self.owners(text, "docs/a.md"), ("@shallow",))
        self.assertEqual(self.owners(text, "docs/sub/a.md"), ())
        self.assertEqual(self.owners(text, "lib/test_a.py"), ("@tests",))
        self.assertEqual(self.owners(text, "lib/x/y/test_b.py"), ("@tests",))
        self.assertEqual(self.owners(text, "lib/x/test_ab.py"), ())
        self.assertEqual(self.owners(text, "assets/img/logo.png"), ("@assets",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        text = "* @everyone\n*.md not-a-handle\n"
        self.assertEqual(self.owners(text, "README.md"), ("@everyone",))

    def test_paths_are_normalized(self) -> None:
        self.assertEqual(self.owners("/src/ @src\n", "./src\\main.py"), ("@src",))


class AuditTestCase(unittest.TestCase):
    TEXT = (
        "*.md @docs\n"
        "/src/ @core @org/reviewers\n"
        "/src/legacy/ @old\n"
        "/src/legacy/ @legacy\n"
        "/vendor/\n"
        "*.txt bogus\n"
        "/missing/ @ghost\n"
    )
    FILES = [
        "src/main.py",
        "src/legacy/old.py",
        "README.md",
        "vendor/lib.c",
        "scripts/run.sh",
        "notes.txt",
        "src/main.py",
    ]

    def setUp(self) -> None:
        self.audit = audit_codeowners(self.TEXT, self.FILES)

    def test_effective_owners_and_unowned_files(self) -> None:
        self.assertEqual(
            self.audit.owners,
            {
                "README.md": ("@docs",),
                "notes.txt": (),
                "scripts/run.sh": (),
                "src/legacy/old.py": ("@legacy",),
                "src/main.py": ("@core", "@org/reviewers"),
                "vendor/lib.c": (),
            },
        )
        self.assertEqual(self.audit.unowned, ("notes.txt", "scripts/run.sh", "vendor/lib.c"))

    def test_dead_rules_are_shadowed_rules_only(self) -> None:
        self.assertEqual([rule.line for rule in self.audit.dead_rules], [3])

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(6, "bogus"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.audit.owner_file_counts.items()),
            [("@core", 1), ("@docs", 1), ("@legacy", 1), ("@org/reviewers", 1)],
        )
        self.assertEqual(self.audit.coverage_percent, 50.0)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_codeowners(self.TEXT, reversed(self.FILES)), self.audit)

    def test_coverage_rounding_and_empty_input(self) -> None:
        self.assertEqual(audit_codeowners("a @x\n", ["a", "b", "c"]).coverage_percent, 33.33)
        self.assertEqual(audit_codeowners("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
