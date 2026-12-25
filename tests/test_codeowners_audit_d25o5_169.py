import unittest

from repo_ready.codeowners_audit_d25o5_169 import (
    DeadRule,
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
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            [
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ],
        )

    def test_owner_validation(self) -> None:
        for owner in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "@a--b", "dev@localhost"):
            self.assertFalse(is_valid_owner(owner), owner)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))

    def test_order_reversal_changes_owner(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n*.js @js\n", "src/app.js"), ("@js",))

    def test_unanchored_matches_at_any_depth(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))

    def test_anchored_matches_only_at_root(self) -> None:
        content = "/build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_middle_slash_anchors_pattern(self) -> None:
        content = "docs/api @api\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@api",))
        self.assertEqual(owners_of(content, "web/docs/api/index.md"), ())

    def test_directory_prefix_and_trailing_slash(self) -> None:
        self.assertEqual(owners_of("/apps @apps\n", "apps/web/main.py"), ("@apps",))
        self.assertEqual(owners_of("/apps/ @apps\n", "apps"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("docs/* @docs\n", "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of("docs/* @docs\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("docs/** @docs\n", "docs/sub/a.md"), ("@docs",))
        self.assertEqual(owners_of("a/**/z.txt @z\n", "a/z.txt"), ("@z",))
        self.assertEqual(owners_of("a/**/z.txt @z\n", "a/b/c/z.txt"), ("@z",))
        self.assertEqual(owners_of("file?.txt @q\n", "x/file1.txt"), ("@q",))
        self.assertEqual(owners_of("file?.txt @q\n", "file10.txt"), ())

    def test_ownerless_rule_unassigns(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "x.py"), ("@all",))


class TestAudit(unittest.TestCase):
    def test_report(self) -> None:
        rules = parse_codeowners(
            "*.md @docs\n"
            "/src/ @core\n"
            "/src/legacy/ @old\n"
            "/src/ @core @org/reviewers\n"
            "/missing/ @ghost\n"
            "*.cfg bogus\n"
        )
        files = ["src/b.py", "/README.md", "src/legacy/a.py", "tools/run.sh", "setup.cfg"]
        report = audit_ownership(rules, files)

        self.assertEqual(
            report.owners_by_path,
            {
                "README.md": ("@docs",),
                "setup.cfg": (),
                "src/b.py": ("@core", "@org/reviewers"),
                "src/legacy/a.py": ("@core", "@org/reviewers"),
                "tools/run.sh": (),
            },
        )
        self.assertEqual(report.unowned, ("setup.cfg", "tools/run.sh"))
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[1], "shadowed"),
                DeadRule(rules[2], "shadowed"),
                DeadRule(rules[4], "no-match"),
            ),
        )
        self.assertEqual(report.invalid_owners, ((6, "bogus"),))
        self.assertEqual(
            list(report.owner_file_counts.items()),
            [("@core", 2), ("@docs", 1), ("@org/reviewers", 2)],
        )
        self.assertEqual(report.coverage_percent, 60.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        rules = parse_codeowners("* @a\n/x/ @b\n")
        files = ["x/1", "y", "x/2", "z"]
        self.assertEqual(audit_ownership(rules, files), audit_ownership(rules, reversed(files)))

    def test_coverage_rounding_and_empty(self) -> None:
        rules = parse_codeowners("/a @a\n")
        self.assertEqual(audit_ownership(rules, ["a", "b", "c"]).coverage_percent, 33.33)
        self.assertEqual(audit_ownership(rules, []).coverage_percent, 100.0)
        self.assertEqual(audit_ownership([], ["a"]).unowned, ("a",))


if __name__ == "__main__":
    unittest.main()
