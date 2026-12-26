import unittest

from repo_ready.codeowners_audit_d26o7c_057 import (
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
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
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

    def test_owner_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "dev@", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))

    def test_order_reversal_changes_owner(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n*.js @js\n", "src/app.js"), ("@js",))

    def test_rule_without_owners_unowns_paths(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_rule_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @all\n*.md not-a-handle\n", "README.md"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        content = "build/ @b\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@b",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@b",))
        self.assertEqual(owners_of(content, "build"), ())

    def test_anchored_patterns_match_from_root_only(self) -> None:
        for content in ("/build/ @b\n", "docs/api @b\n"):
            first = content.split()[0].strip("/")
            self.assertEqual(owners_of(content, f"{first}/x.txt"), ("@b",))
            self.assertEqual(owners_of(content, f"pkg/{first}/x.txt"), ())

    def test_directory_prefix_without_trailing_slash(self) -> None:
        self.assertEqual(owners_of("/docs @d\n", "docs/a/b.md"), ("@d",))
        self.assertEqual(owners_of("/docs @d\n", "docsite/a.md"), ())

    def test_single_star_matches_direct_children_only(self) -> None:
        content = "docs/* @d\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@d",))
        self.assertEqual(owners_of(content, "docs/sub/a.md"), ())

    def test_wildcards(self) -> None:
        self.assertEqual(owners_of("*.py @p\n", "a/b/c.py"), ("@p",))
        self.assertEqual(owners_of("file?.txt @f\n", "file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "file10.txt"), ())
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("a/**/z @z\n", "a/z"), ("@z",))
        self.assertEqual(owners_of("a/**/z @z\n", "a/b/c/z"), ("@z",))
        self.assertEqual(owners_of("/a/** @a\n", "a/b/c"), ("@a",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "* @all\n"
        "*.md @docs\n"
        "/src/ @core dev@example.com\n"
        "/src/*.py @py\n"
        "/legacy/ @old\n"
        "/src/gen/\n"
        "*.cfg bad-handle\n"
    )
    FILES = [
        "README.md",
        "src/app.py",
        "src/lib/util.py",
        "./src/gen/out.py",
        "setup.cfg",
        "src/app.py",
    ]

    def test_resolves_owners_and_unowned(self) -> None:
        audit = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(
            audit.owners_by_path,
            {
                "README.md": ("@docs",),
                "setup.cfg": ("@all",),
                "src/app.py": ("@py",),
                "src/gen/out.py": (),
                "src/lib/util.py": ("@core", "dev@example.com"),
            },
        )
        self.assertEqual(audit.unowned, ("src/gen/out.py",))

    def test_dead_rules(self) -> None:
        audit = audit_ownership("/src/ @a\n/src/*.py @b\n/src/ @c\n/legacy/ @d\n", ["src/x.py"])
        self.assertEqual(
            audit.dead_rules,
            (
                DeadRule(1, "/src/", "shadowed"),
                DeadRule(2, "/src/*.py", "shadowed"),
                DeadRule(4, "/legacy/", "no-match"),
            ),
        )

    def test_reports_invalid_owners(self) -> None:
        audit = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(audit.invalid_owners, (InvalidOwner(7, "*.cfg", "bad-handle"),))
        self.assertIn(DeadRule(7, "*.cfg", "invalid-owner"), audit.dead_rules)
        self.assertIn(DeadRule(5, "/legacy/", "no-match"), audit.dead_rules)

    def test_counts_and_coverage_are_deterministic(self) -> None:
        audit = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(
            list(audit.owner_file_counts.items()),
            [("@all", 1), ("@core", 1), ("@docs", 1), ("@py", 1), ("dev@example.com", 1)],
        )
        self.assertEqual(audit.coverage_percent, 80.0)
        self.assertEqual(audit, audit_ownership(self.CONTENT, reversed(self.FILES)))

    def test_all_unowned_and_empty_inputs(self) -> None:
        audit = audit_ownership("# nothing\n", ["a.txt", "b/c.txt", "d.txt"])
        self.assertEqual(audit.unowned, ("a.txt", "b/c.txt", "d.txt"))
        self.assertEqual(audit.coverage_percent, 0.0)
        self.assertEqual(audit_ownership("* @all\n", ["a", "b", "c"]).coverage_percent, 100.0)
        self.assertEqual(audit_ownership("* @all\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
