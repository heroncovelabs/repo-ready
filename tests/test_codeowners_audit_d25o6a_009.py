import unittest

from repo_ready.codeowners_audit_d25o6a_009 import (
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\n\\#notes @docs\n")
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [
            (3, "*.py", ("@py",)),
            (4, "\\#notes", ("@docs",)),
        ])
        self.assertTrue(match_pattern("\\#notes", "#notes"))

    def test_owner_handle_validation(self) -> None:
        for token in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@a--b", "not-an-email@"):
            self.assertFalse(is_valid_owner(token), token)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_and_globs(self) -> None:
        self.assertTrue(match_pattern("apps/", "apps/web/main.js"))
        self.assertFalse(match_pattern("apps/", "apps"))
        self.assertTrue(match_pattern("docs/*", "docs/readme.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/readme.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("src/**/test_?.py", "src/a/b/test_x.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/mod.py"))
        self.assertTrue(match_pattern("/*", "setup.cfg"))
        self.assertFalse(match_pattern("/*", "src/setup.cfg"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.js @js\n/apps/ @apps\n"
        self.assertEqual(owners_of(content, "README"), ("@everyone",))
        self.assertEqual(owners_of(content, "lib/x.js"), ("@js",))
        self.assertEqual(owners_of(content, "apps/x.js"), ("@apps",))

    def test_order_reversal_changes_owner(self) -> None:
        self.assertEqual(owners_of("/apps/ @apps\n*.js @js\n", "apps/x.js"), ("@js",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_line_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py @py bogus\n", "a.py"), ("@all",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global\n"
        "*.py @py\n"
        "/src/ @core @py\n"
        "/docs/ @docs\n"
        "/legacy/ bad-handle\n"
        "*.txt @text\n"
    )
    FILES = ["src/a.py", "./src/b.py", "docs/x.md", "tools/run.py", "README", "src/a.py"]

    def test_resolves_owners_and_unowned_files(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.owners, {
            "README": (),
            "docs/x.md": ("@docs",),
            "src/a.py": ("@core", "@py"),
            "src/b.py": ("@core", "@py"),
            "tools/run.py": ("@py",),
        })
        self.assertEqual(report.unowned, ("README",))

    def test_dead_rules_and_invalid_owners(self) -> None:
        report = audit_coverage("*.py @py\n/src/ @core\n/docs/ @docs\n", ["src/a.py"])
        self.assertEqual([(d.rule.line, d.shadowed_by) for d in report.dead_rules], [(1, (2,))])
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.invalid_owners, ((5, "bad-handle"),))

    def test_counts_and_coverage_are_deterministic(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(list(report.owner_counts.items()), [
            ("@py", 3), ("@core", 2), ("@docs", 1),
        ])
        self.assertEqual(report.coverage_percent, 80.0)
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})


if __name__ == "__main__":
    unittest.main()
