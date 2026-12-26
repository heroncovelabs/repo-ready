import unittest

from repo_ready.codeowners_audit_d25o6a_145 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_keeps_line_numbers(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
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
        for valid in ("@alice", "@a-b", "@org/team.name", "dev@example.com"):
            self.assertTrue(is_valid_owner(valid), valid)
        for invalid in ("alice", "@-alice", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(invalid), invalid)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))
        reordered = "/src/legacy/ @legacy\n*.py @py\n* @all\n"
        self.assertEqual(owners_of(reordered, "src/legacy/old.py"), ("@all",))

    def test_anchored_vs_unanchored(self) -> None:
        self.assertEqual(owners_of("/build/ @b\n", "build/out.txt"), ("@b",))
        self.assertEqual(owners_of("/build/ @b\n", "pkg/build/out.txt"), ())
        self.assertEqual(owners_of("build/ @b\n", "pkg/build/out.txt"), ("@b",))
        self.assertEqual(owners_of("docs/api @d\n", "docs/api/x.md"), ("@d",))
        self.assertEqual(owners_of("docs/api @d\n", "src/docs/api/x.md"), ())
        self.assertTrue(OwnerRule(1, "docs/api", ()).anchored)
        self.assertFalse(OwnerRule(1, "docs/", ()).anchored)

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("docs/** @d\n", "docs/sub/a.md"), ("@d",))
        self.assertEqual(owners_of("**/tests/*.py @t\n", "a/b/tests/t.py"), ("@t",))
        self.assertEqual(owners_of("file?.txt @f\n", "x/file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "x/file10.txt"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "*.md @docs\n"  # line 1: shadowed by line 4 for every .md file
        "/src/ @core\n"
        "*.rs @rust\n"  # line 3: matches nothing
        "* @all\n"
        "/src/ @core @org/reviewers\n"
        "/generated/\n"
        "*.py bad-handle\n"
    )
    PATHS = ["README.md", "src/main.py", "src/util.py", "generated/a.py", "./docs/x.md"]

    def test_effective_owners_and_unowned(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(
            audit.owners,
            {
                "README.md": ("@all",),
                "docs/x.md": ("@all",),
                "generated/a.py": (),
                "src/main.py": ("@core", "@org/reviewers"),
                "src/util.py": ("@core", "@org/reviewers"),
            },
        )
        self.assertEqual(audit.unowned, ("generated/a.py",))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(
            audit.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[1], "shadowed", (5,)),
                DeadRule(rules[2], "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(audit.invalid_owners, (InvalidOwner(7, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(
            list(audit.owner_counts.items()),
            [("@all", 2), ("@core", 2), ("@org/reviewers", 2)],
        )
        self.assertEqual(audit.coverage_percent, 80.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = audit_ownership(self.CONTENT, self.PATHS)
        backward = audit_ownership(self.CONTENT, list(reversed(self.PATHS)) + ["README.md"])
        self.assertEqual(forward, backward)
        self.assertEqual(list(forward.owners), sorted(forward.owners))

    def test_empty_inputs(self) -> None:
        audit = audit_ownership("", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit_ownership("", ["a.txt"]).unowned, ("a.txt",))
        self.assertEqual(audit_ownership("", ["a.txt"]).coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
