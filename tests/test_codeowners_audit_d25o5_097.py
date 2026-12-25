import unittest

from repo_ready.codeowners_audit_d25o5_097 import (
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
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_earlier_rule_loses_when_reordered(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@py",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("build/ @ci\n")
        self.assertFalse(rules[0].anchored)
        self.assertEqual(resolve_owners(rules, "build/out.o"), ("@ci",))
        self.assertEqual(resolve_owners(rules, "pkg/build/out.o"), ("@ci",))
        self.assertEqual(resolve_owners(rules, "build"), ())

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        for pattern in ("/build/", "pkg/build"):
            rules = parse_codeowners(f"{pattern} @ci\n")
            self.assertTrue(rules[0].anchored, pattern)
        self.assertEqual(owners_of("/build/ @ci\n", "build/out.o"), ("@ci",))
        self.assertEqual(owners_of("/build/ @ci\n", "pkg/build/out.o"), ())
        self.assertEqual(owners_of("pkg/build @ci\n", "pkg/build/out.o"), ("@ci",))
        self.assertEqual(owners_of("pkg/build @ci\n", "x/pkg/build/out.o"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("docs/* @docs\n", "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of("docs/* @docs\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("docs/** @docs\n", "docs/sub/a.md"), ("@docs",))
        self.assertEqual(owners_of("**/test_*.py @qa\n", "a/b/test_x.py"), ("@qa",))
        self.assertEqual(owners_of("**/test_*.py @qa\n", "test_x.py"), ("@qa",))
        self.assertEqual(owners_of("src/*.py @py\n", "src/sub/a.py"), ())
        self.assertEqual(owners_of("file?.txt @t\n", "dir/file1.txt"), ("@t",))
        self.assertEqual(owners_of("file?.txt @t\n", "file10.txt"), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/api/ @api @core\n"
        "*.py @py\n"
        "/scripts/ @ops\n"
        "/missing/ @ghost\n"
        "/src/api/v1/ not-a-handle\n"
    )
    PATHS = [
        "README.md",
        "src/api/handlers.py",
        "src/api/routes.py",
        "src/api/v1/legacy.go",
        "src/main.go",
        "tools/run.sh",
        "Makefile",
        "src/main.go",
    ]

    def test_assignments_and_unowned(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(
            audit.assignments,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "src/api/handlers.py": ("@py",),
                "src/api/routes.py": ("@py",),
                "src/api/v1/legacy.go": ("not-a-handle",),
                "src/main.go": ("@core",),
                "tools/run.sh": (),
            },
        )
        self.assertEqual(audit.unowned, ("Makefile", "tools/run.sh"))

    def test_dead_rules(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(
            audit.dead_rules,
            (
                DeadRule(4, "/src/api/", "shadowed", (5, 8)),
                DeadRule(6, "/scripts/", "no-match"),
                DeadRule(7, "/missing/", "no-match"),
            ),
        )

    def test_invalid_owners(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(audit.invalid_owners, (InvalidOwner(8, "not-a-handle"),))

    def test_owner_counts_and_coverage_are_deterministic(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(
            list(audit.owner_counts.items()),
            [("@py", 2), ("@core", 1), ("@docs", 1), ("not-a-handle", 1)],
        )
        self.assertEqual(audit.coverage_percent, 71.43)
        self.assertEqual(audit, audit_ownership(self.CONTENT, reversed(self.PATHS)))

    def test_shared_owners_are_counted_once_per_file(self) -> None:
        audit = audit_ownership("* @a @a @b\n", ["x", "y"])
        self.assertEqual(audit.owner_counts, {"@a": 2, "@b": 2})
        self.assertEqual(audit.coverage_percent, 100.0)

    def test_empty_inputs(self) -> None:
        audit = audit_ownership("", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.unowned, ())
        self.assertEqual(audit_ownership("", ["a.txt"]).coverage_percent, 0.0)

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_ownership("* @a\n", ["../secret"])


if __name__ == "__main__":
    unittest.main()
