import unittest

from repo_ready.codeowners_audit_d25o4_184 import (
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
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n\\#notes @me\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
            ),
        )
        self.assertTrue(rules[2].matches("#notes"))

    def test_owner_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))

    def test_order_reversed_changes_winner(self) -> None:
        content = "/src/ @src\n*.js @js\n* @all\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@all",))

    def test_unanchored_matches_at_any_depth(self) -> None:
        content = "build/ @build\n*.md @docs\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "a/b/notes.md"), ("@docs",))

    def test_anchored_matches_only_at_root(self) -> None:
        content = "/build/ @build\napps/web @web\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())
        self.assertEqual(owners_of(content, "apps/web/index.ts"), ("@web",))
        self.assertEqual(owners_of(content, "x/apps/web/index.ts"), ())

    def test_directory_prefix_and_globs(self) -> None:
        content = "docs/* @docs\n**/logs @logs\nsrc/**/test_?.py @qa\nvendor/** @vendor\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/deep/a.md"), ())
        self.assertEqual(owners_of(content, "x/y/logs/today.txt"), ("@logs",))
        self.assertEqual(owners_of(content, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/a/b/test_b.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/test_ab.py"), ())
        self.assertEqual(owners_of(content, "vendor/lib/x.c"), ("@vendor",))

    def test_invalid_line_is_skipped_and_ownerless_rule_unowns(self) -> None:
        content = "* @all\n*.py not-a-handle\n/gen/\n"
        self.assertEqual(owners_of(content, "app.py"), ("@all",))
        self.assertEqual(owners_of(content, "gen/app.py"), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "* @all\n"  # line 1: shadowed by lines 2 and 3
        "*.py @py\n"
        "/docs/ @docs dev@example.com\n"
        "/legacy/ @old\n"  # line 4: matches nothing
        "*.md\n"  # line 5: unowns markdown outside docs
        "/docs/ @docs\n"  # line 6: shadows line 3
        "*.sh bad handle\n"
    )
    FILES = ["b.py", "docs/guide.md", "README.md", "a.py", "docs/api.md", "a.py"]

    def test_assignments_unowned_and_counts(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.assignments,
            {
                "README.md": (),
                "a.py": ("@py",),
                "b.py": ("@py",),
                "docs/api.md": ("@docs",),
                "docs/guide.md": ("@docs",),
            },
        )
        self.assertEqual(report.unowned, ("README.md",))
        self.assertEqual(list(report.owner_file_counts.items()), [("@docs", 2), ("@py", 2)])
        self.assertEqual(report.coverage_percent, 80.0)

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (2, 5, 6)),
                DeadRule(rules[2], "shadowed", (6,)),
                DeadRule(rules[3], "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.invalid_owners, (InvalidOwner(7, "bad"), InvalidOwner(7, "handle"))
        )

    def test_all_unowned_without_rules(self) -> None:
        report = audit_coverage("# nothing\n", ["x.txt", "y/z.txt"])
        self.assertEqual(report.unowned, ("x.txt", "y/z.txt"))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_file_counts, {})

    def test_empty_file_list_and_rounding(self) -> None:
        self.assertEqual(audit_coverage("* @all\n", []).coverage_percent, 100.0)
        report = audit_coverage("*.py @py\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_deterministic_regardless_of_input_order(self) -> None:
        first = audit_coverage(self.CONTENT, self.FILES)
        second = audit_coverage(self.CONTENT, list(reversed(self.FILES)))
        self.assertEqual(first, second)
        self.assertEqual(list(first.assignments), list(second.assignments))


if __name__ == "__main__":
    unittest.main()
