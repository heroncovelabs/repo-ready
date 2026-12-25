import unittest

from repo_ready.codeowners_audit_d25o1_189 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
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

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("octocat", "@-bad", "@bad-", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))

    def test_earlier_rule_does_not_override_later(self) -> None:
        content = "/src/ @src\n* @default\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @default\n/src/ @src not-a-handle\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("Makefile @build\n", "Makefile"), ("@build",))
        self.assertEqual(owners_of("Makefile @build\n", "a/b/Makefile"), ("@build",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/Makefile @build\n", "Makefile"), ("@build",))
        self.assertEqual(owners_of("/Makefile @build\n", "a/Makefile"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        self.assertEqual(owners_of("src/api @api\n", "src/api/x.py"), ("@api",))
        self.assertEqual(owners_of("src/api @api\n", "lib/src/api/x.py"), ())

    def test_unanchored_directory_prefix(self) -> None:
        self.assertEqual(owners_of("apps/ @apps\n", "apps/web/main.ts"), ("@apps",))
        self.assertEqual(owners_of("apps/ @apps\n", "pkg/apps/main.ts"), ("@apps",))
        self.assertEqual(owners_of("apps/ @apps\n", "apps"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertEqual(owners_of("docs/* @docs\n", "docs/intro.md"), ("@docs",))
        self.assertEqual(owners_of("docs/* @docs\n", "docs/guide/intro.md"), ())

    def test_wildcards_do_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("/src/*.py @py\n", "src/a.py"), ("@py",))
        self.assertEqual(owners_of("/src/*.py @py\n", "src/pkg/a.py"), ())
        self.assertEqual(owners_of("v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("v?.txt @v\n", "v10.txt"), ())

    def test_double_star(self) -> None:
        self.assertEqual(owners_of("**/logs @ops\n", "a/b/logs/x.log"), ("@ops",))
        self.assertEqual(owners_of("/docs/** @docs\n", "docs/a/b.md"), ("@docs",))
        self.assertEqual(owners_of("/a/**/z.txt @z\n", "a/z.txt"), ("@z",))
        self.assertEqual(owners_of("/a/**/z.txt @z\n", "a/b/c/z.txt"), ("@z",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global owners\n"
        "* @default\n"
        "*.md @docs\n"
        "/docs/ @writers\n"
        "/legacy/ @old\n"
        "/src/ @dev @org/core\n"
        "/src/gen/\n"
        "/tools/ ops@example.com bogus\n"
    )
    FILES = [
        "README.md",
        "docs/guide.md",
        "src/main.py",
        "src/gen/out.py",
        "setup.py",
        "tools/run.sh",
        "./src/main.py",
    ]

    def setUp(self) -> None:
        self.audit = audit_ownership(self.CONTENT, self.FILES)

    def test_effective_owners_and_unowned(self) -> None:
        self.assertEqual(
            dict(self.audit.owners),
            {
                "README.md": ("@docs",),
                "docs/guide.md": ("@writers",),
                "setup.py": ("@default",),
                "src/main.py": ("@dev", "@org/core"),
                "tools/run.sh": ("@default",),
            },
        )
        self.assertEqual(self.audit.unowned, ("src/gen/out.py",))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.audit.dead_rules,
            (DeadRule(5, "/legacy/", "unmatched"),),
        )

    def test_shadowed_rule(self) -> None:
        audit = audit_ownership("/src/*.py @py\n/src/ @src\n", ["src/a.py", "src/b.py"])
        self.assertEqual(audit.dead_rules, (DeadRule(1, "/src/*.py", "shadowed", (2,)),))

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        audit = audit_ownership("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(audit.dead_rules, ())

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(8, "bogus"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.audit.owner_file_counts.items()),
            [("@default", 2), ("@dev", 1), ("@docs", 1), ("@org/core", 1), ("@writers", 1)],
        )
        self.assertEqual(self.audit.coverage_percent, 83.33)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_ownership(self.CONTENT, reversed(self.FILES)), self.audit)

    def test_no_rules_leaves_everything_unowned(self) -> None:
        audit = audit_ownership("# nothing\n", ["b.py", "a.py"])
        self.assertEqual(audit.unowned, ("a.py", "b.py"))
        self.assertEqual(audit.coverage_percent, 0.0)
        self.assertEqual(dict(audit.owner_file_counts), {})

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_ownership("* @a\n", []).coverage_percent, 100.0)

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_ownership("* @a\n", ["../secret"])


if __name__ == "__main__":
    unittest.main()
