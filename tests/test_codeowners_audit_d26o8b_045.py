import unittest

from repo_ready.codeowners_audit_d26o8b_045 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_rule,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    rule = resolve_rule(parse_codeowners(content), path)
    return rule.owners if rule else ()


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py # trailing comment\n\\#notes.txt @docs\n"
        self.assertEqual(
            parse_codeowners(content),
            (OwnerRule(3, "*.py", ("@py",)), OwnerRule(4, "\\#notes.txt", ("@docs",))),
        )

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        self.assertEqual(owners_of("\\#notes.txt @docs\n", "#notes.txt"), ("@docs",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/web/ @web\n*.js @js\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@js",))

    def test_rule_without_owners_unowns_paths(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.md bad!handle\n", "README.md"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @ops\n", "src/build/out.o"), ("@ops",))
        self.assertEqual(owners_of("build/ @ops\n", "build/out.o"), ("@ops",))

    def test_anchored_pattern_only_matches_at_root(self) -> None:
        self.assertEqual(owners_of("/build/ @ops\n", "build/out.o"), ("@ops",))
        self.assertEqual(owners_of("/build/ @ops\n", "src/build/out.o"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        self.assertEqual(owners_of("docs/api @docs\n", "docs/api/index.md"), ("@docs",))
        self.assertEqual(owners_of("docs/api @docs\n", "src/docs/api/index.md"), ())

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertEqual(owners_of("/apps/ @apps\n", "apps/web/src/main.ts"), ("@apps",))

    def test_trailing_slash_requires_directory(self) -> None:
        self.assertEqual(owners_of("logs/ @ops\n", "logs"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertEqual(owners_of("docs/* @docs\n", "docs/intro.md"), ("@docs",))
        self.assertEqual(owners_of("docs/* @docs\n", "docs/guide/intro.md"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/logs @ops\n", "a/b/logs/x.log"), ("@ops",))
        self.assertEqual(owners_of("docs/** @docs\n", "docs/a/b/c.md"), ("@docs",))

    def test_wildcards_do_not_cross_slashes(self) -> None:
        self.assertEqual(owners_of("/src/*.py @py\n", "src/pkg/mod.py"), ())
        self.assertEqual(owners_of("/src/?.py @py\n", "src/a.py"), ("@py",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/legacy/ @legacy\n"
        "/src/ @core @org/platform\n"
        "*.txt not-a-handle\n"
        "/missing/ @ghost\n"
    )
    FILES = ["src/app.py", "src/legacy/old.py", "README.md", "notes.txt", "Makefile"]

    def test_resolves_owners_and_unowned_paths(self) -> None:
        report = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(
            report.owners_by_path,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "notes.txt": (),
                "src/app.py": ("@core", "@org/platform"),
                "src/legacy/old.py": ("@core", "@org/platform"),
            },
        )
        self.assertEqual(report.unowned, ("Makefile", "notes.txt"))

    def test_detects_shadowed_and_unmatched_dead_rules(self) -> None:
        report = audit_ownership(self.CONTENT, self.FILES)
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[1], (5,)),
                DeadRule(rules[2], (5,)),
                DeadRule(rules[5], ()),
            ),
        )

    def test_reports_invalid_owner_handles(self) -> None:
        report = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(6, "*.txt", "not-a-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(
            list(report.owner_file_counts.items()),
            [("@core", 2), ("@docs", 1), ("@org/platform", 2)],
        )
        self.assertEqual(report.coverage_percent, 60.0)

    def test_result_is_independent_of_input_order(self) -> None:
        forward = audit_ownership(self.CONTENT, self.FILES)
        backward = audit_ownership(self.CONTENT, list(reversed(self.FILES)) + ["/src/app.py"])
        self.assertEqual(forward, backward)

    def test_no_files_is_full_coverage(self) -> None:
        self.assertEqual(audit_ownership("* @all\n", []).coverage_percent, 100.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        report = audit_ownership("/a/ @a\n", ["a/x", "b/y", "c/z"])
        self.assertEqual(report.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
