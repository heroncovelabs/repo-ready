import unittest

from repo_ready.codeowners_audit_d24e1_263 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\n  # indented comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(5, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(6, "\\#notes", ("@me",)),
            ),
        )

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/web/ @web\n*.js @js\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_later_rule_without_owners_unowns(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))

    def test_anchored_pattern_matches_root_only(self) -> None:
        content = "/build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "src/app @app\n"
        self.assertEqual(owners_of(content, "src/app/main.py"), ("@app",))
        self.assertEqual(owners_of(content, "lib/src/app/main.py"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        content = "logs/ @ops\n"
        self.assertEqual(owners_of(content, "logs/today.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "logs"), ())

    def test_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/index.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/api/ref.md"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/tests @qa\n", "a/b/tests/t.py"), ("@qa",))
        self.assertEqual(owners_of("docs/** @docs\n", "docs/a/b.md"), ("@docs",))
        self.assertEqual(owners_of("a/**/z.txt @z\n", "a/z.txt"), ("@z",))
        self.assertEqual(owners_of("a/**/z.txt @z\n", "a/b/c/z.txt"), ("@z",))

    def test_wildcards_do_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("/*.md @docs\n", "README.md"), ("@docs",))
        self.assertEqual(owners_of("/*.md @docs\n", "docs/guide.md"), ())
        self.assertEqual(owners_of("file?.txt @f\n", "x/file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "x/file10.txt"), ())


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@user", "@org/team-a", "dev@example.com", "@a-b"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("user", "@-bad", "@bad-", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)

    def test_invalid_handles_are_ignored_when_resolving(self) -> None:
        self.assertEqual(owners_of("* @good not-a-handle\n", "a.txt"), ("@good",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_codeowners("*.py @py\n", ["b.py", "README.md", "a.py", "b.py"])
        self.assertEqual(
            report.owners_by_path,
            {"README.md": (), "a.py": ("@py",), "b.py": ("@py",)},
        )
        self.assertEqual(report.unowned, ("README.md",))
        self.assertEqual(report.coverage_percent, 66.67)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_codeowners("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})

    def test_per_owner_counts_are_sorted(self) -> None:
        content = "* @zed\n/src/ @org/core @amy\n"
        report = audit_codeowners(content, ["src/b.py", "README.md", "src/a.py"])
        self.assertEqual(report.owner_file_counts, {"@amy": 2, "@org/core": 2, "@zed": 1})
        self.assertEqual(list(report.owner_file_counts), ["@amy", "@org/core", "@zed"])
        self.assertEqual(report.coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.js @js\n/web/ @web\n/missing/ @ghost\n* @default\n"
        report = audit_codeowners(content, ["web/app.js", "lib/util.js"])
        rules = parse_codeowners(content)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[1], "shadowed", (4,)),
                DeadRule(rules[2], "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_codeowners("*.js @js\n/web/ @web\n", ["web/app.js", "lib/util.js"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles_reported(self) -> None:
        content = "* @ok bad-handle\n/docs/ @@nope\n"
        report = audit_codeowners(content, ["docs/a.md", "x.txt"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-handle"), InvalidOwner(2, "@@nope")),
        )
        self.assertEqual(report.unowned, ("docs/a.md",))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @all\n", ["../secret"])


if __name__ == "__main__":
    unittest.main()
