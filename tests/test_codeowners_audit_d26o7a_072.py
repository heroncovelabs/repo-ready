import unittest

from repo_ready.codeowners_audit_d26o7a_072 import (
    Rule,
    audit,
    is_valid_owner,
    match_pattern,
    parse_rules,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_rules(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules("# header\n\n*.py @py-team  # trailing\n\\#notes @docs\n")
        self.assertEqual(
            rules,
            (Rule(3, "*.py", ("@py-team",)), Rule(4, "\\#notes", ("@docs",))),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_rules("vendor/\n"), (Rule(1, "vendor/", ()),))


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.py", "setup.py"))
        self.assertTrue(match_pattern("*.py", "src/pkg/mod.py"))
        self.assertTrue(match_pattern("build/", "a/build/out.o"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build/", "build/out.o"))
        self.assertFalse(match_pattern("/build/", "a/build/out.o"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_owns_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("src/", "src/a/b/c.py"))
        self.assertFalse(match_pattern("src/", "src"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/readme.md"))
        self.assertFalse(match_pattern("docs/*", "docs/api/readme.md"))
        self.assertTrue(match_pattern("docs/**", "docs/api/readme.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertTrue(match_pattern("*", "any/path.txt"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for token in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "not-an-email@"):
            self.assertFalse(is_valid_owner(token), token)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_reversal_changes_owner(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n*.js @js\n", "web/app.js"), ("@js",))

    def test_later_rule_without_owners_unowns(self) -> None:
        self.assertEqual(owners_of("* @all\nvendor/\n", "vendor/lib.c"), ())

    def test_invalid_line_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py @py nobody\n", "a.py"), ("@all",))


class TestAudit(unittest.TestCase):
    FILES = ["src/app.py", "src/util.py", "docs/index.md", "README.md", "/scripts/run.sh"]

    def test_unowned_files_and_coverage(self) -> None:
        report = audit("src/ @core\n/docs/ @docs @core\n", self.FILES)
        self.assertEqual(report.unowned, ("README.md", "scripts/run.sh"))
        self.assertEqual(report.owners["docs/index.md"], ("@docs", "@core"))
        self.assertEqual(report.coverage_percent, 60.0)

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\nsrc/ @core\n/docs/ @docs @core\n"
        first = audit(content, self.FILES)
        second = audit(content, list(reversed(self.FILES)))
        self.assertEqual(first, second)
        self.assertEqual(
            list(first.owner_counts.items()), [("@core", 3), ("@docs", 1), ("@zed", 2)]
        )
        self.assertEqual(first.coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "src/*.py @py\nsrc/ @core\nlegacy/ @old\n"
        report = audit(content, self.FILES)
        dead = [(item.rule.line, item.overridden_by) for item in report.dead_rules]
        self.assertEqual(dead, [(1, (2,)), (3, ())])

    def test_invalid_owner_handles_reported(self) -> None:
        report = audit("* @all\nsrc/ core-team\n", self.FILES)
        self.assertEqual([rule.line for rule in report.invalid_rules], [2])
        self.assertEqual(report.invalid_rules[0].invalid_owners, ("core-team",))
        self.assertEqual(report.owners["src/app.py"], ("@all",))
        self.assertEqual(report.dead_rules, ())

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})

    def test_coverage_is_rounded(self) -> None:
        report = audit("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
