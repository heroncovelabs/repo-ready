import unittest

from repo_ready.codeowners_audit_m23_d03 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py-team  # trailing comment\n"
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

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@my-org/web_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build", "build/out.txt"))
        self.assertTrue(pattern_matches("build", "src/build/out.txt"))
        self.assertTrue(pattern_matches("*.md", "docs/deep/guide.md"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/out.txt"))
        self.assertFalse(pattern_matches("/build", "src/build/out.txt"))
        self.assertTrue(pattern_matches("src/app", "src/app/main.py"))
        self.assertFalse(pattern_matches("src/app", "lib/src/app/main.py"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(pattern_matches("docs/", "docs/a/b.md"))
        self.assertTrue(pattern_matches("docs/", "pkg/docs/a.md"))
        self.assertFalse(pattern_matches("docs/", "docs"))
        self.assertFalse(pattern_matches("docs/", "docsite/a.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/a.md"))
        self.assertTrue(pattern_matches("docs/**", "docs/sub/a.md"))
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file10.txt"))
        self.assertTrue(pattern_matches("*", "any/where/file"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/a.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/a.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/web/ @web\n*.js @js\n* @default\n"
        self.assertEqual(owners_of(content, "web/a.js"), ("@default",))

    def test_ownerless_rule_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        content = "* @default\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "a.py"), ("@default",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(
            "/src/ @core\n*.md @docs @core\n",
            ["src/a.py", "README.md", "setup.cfg", "tools/run.sh", "src/a.py"],
        )
        self.assertEqual(report.unowned, ("setup.cfg", "tools/run.sh"))
        self.assertEqual(
            report.owners_by_path,
            {
                "README.md": ("@docs", "@core"),
                "setup.cfg": (),
                "src/a.py": ("@core",),
                "tools/run.sh": (),
            },
        )
        self.assertEqual(report.owner_file_counts, {"@core": 2, "@docs": 1})
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_is_rounded_and_empty_list_is_full(self) -> None:
        report = audit_coverage("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.py @py\n/src/ @core\n/legacy/ @old\n* @all\n"
        report = audit_coverage(content, ["src/a.py", "main.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (4,)),
                DeadRule(2, "/src/", "shadowed", (4,)),
                DeadRule(3, "/legacy/", "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("*.py @py\n/src/ @core\n", ["src/a.py", "main.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @ok bad-handle @org/\n", ["a.txt"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-handle"), InvalidOwner(1, "@org/")),
        )
        self.assertEqual(report.unowned, ("a.txt",))
        self.assertEqual(report.dead_rules, ())

    def test_result_is_deterministic(self) -> None:
        content = "* @b\n*.py @a @b\n"
        paths = ["z.py", "a.txt", "m.py"]
        first = audit_coverage(content, paths)
        second = audit_coverage(content, list(reversed(paths)))
        self.assertEqual(first, second)
        self.assertEqual(list(first.owner_file_counts), ["@a", "@b"])
        self.assertEqual(list(first.owners_by_path), ["a.txt", "m.py", "z.py"])


if __name__ == "__main__":
    unittest.main()
