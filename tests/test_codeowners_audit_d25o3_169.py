import unittest

from repo_ready.codeowners_audit_d25o3_169 import (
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
            "# header\n\n*.py @py-team  # trailing\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/orphan\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/orphan", ()),
            ),
        )

    def test_owner_handle_validation(self) -> None:
        for token in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@" + "a" * 40, "dev@local"):
            self.assertFalse(is_valid_owner(token), token)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_earlier_rule_loses_when_order_is_reversed(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @all\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@all",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        for content in ("/build/ @build\n", "pkg/build/ @build\n"):
            rule = parse_codeowners(content)[0]
            self.assertTrue(rule.anchored)
        self.assertEqual(owners_of("/build/ @build\n", "build/out.o"), ("@build",))
        self.assertEqual(owners_of("/build/ @build\n", "pkg/build/out.o"), ())
        self.assertEqual(owners_of("pkg/build/ @b\n", "x/pkg/build/out.o"), ())

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertEqual(owners_of("/docs @docs\n", "docs/a/b/c.md"), ("@docs",))
        self.assertEqual(owners_of("docs/ @docs\n", "docs"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("docs/** @d\n", "docs/sub/a.md"), ("@d",))
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x.log"), ("@l",))
        self.assertEqual(owners_of("v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("v?.txt @v\n", "v10.txt"), ())
        self.assertEqual(owners_of("src/*.py @p\n", "src/pkg/a.py"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        content = "* @all\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "a.py"), ("@all",))

    def test_ownerless_rule_makes_path_unowned(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# no global fallback rule\n"
        "*.md @docs\n"
        "/src/ @core @org/reviewers\n"
        "*.py @py\n"
        "/src/gen/\n"
        "/assets/ @design\n"
        "/old/ @nobody\n"
        "/lib/ bad-handle\n"
    )
    PATHS = [
        "README.md",
        "src/app.py",
        "src/util.c",
        "src/gen/model.py",
        "lib/x.c",
        "Makefile",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.audit = audit_coverage(self.CONTENT, self.PATHS)

    def test_effective_owners_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.audit.owners,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "lib/x.c": (),
                "src/app.py": ("@py",),
                "src/gen/model.py": (),
                "src/util.c": ("@core", "@org/reviewers"),
            },
        )
        self.assertEqual(list(self.audit.owners), sorted(self.audit.owners))

    def test_unowned_paths(self) -> None:
        self.assertEqual(self.audit.unowned, ("Makefile", "lib/x.c", "src/gen/model.py"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.audit.dead_rules,
            (DeadRule(rules[4], ()), DeadRule(rules[5], ())),
        )

    def test_shadowed_rule_reports_overriding_lines(self) -> None:
        content = "/src/ @core\n*.py @py\n/src/gen/ @gen\n"
        audit = audit_coverage(content, ["src/a.py", "src/gen/b.c"])
        rule = parse_codeowners(content)[0]
        self.assertEqual(audit.dead_rules, (DeadRule(rule, (2, 3)),))

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(8, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.audit.owner_counts,
            {"@core": 1, "@docs": 1, "@org/reviewers": 1, "@py": 1},
        )
        self.assertEqual(self.audit.coverage_percent, 50.0)

    def test_audit_is_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.PATHS)), self.audit)

    def test_coverage_rounding_and_empty_input(self) -> None:
        audit = audit_coverage("*.py @py\n", ["a.py", "b.c", "c.c"])
        self.assertEqual(audit.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @all\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
