import unittest

from repo_ready.codeowners_audit_d25o5_072 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    match_rule,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        text = "# header\n\n*.py @py  # inline comment\n\\#notes.txt @docs\n"
        rules = parse_codeowners(text)
        self.assertEqual(
            rules,
            [
                OwnerRule(line=3, pattern="*.py", owners=("@py",)),
                OwnerRule(line=4, pattern="#notes.txt", owners=("@docs",)),
            ],
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n")[0].owners, ())


class TestMatching(unittest.TestCase):
    def match(self, pattern: str, path: str) -> bool:
        return OwnerRule(line=1, pattern=pattern, owners=()).matches(path)

    def test_unanchored_matches_any_depth(self) -> None:
        self.assertTrue(self.match("*.js", "app.js"))
        self.assertTrue(self.match("*.js", "web/src/app.js"))
        self.assertTrue(self.match("logs/", "deep/logs/a.txt"))

    def test_anchored_matches_only_root(self) -> None:
        self.assertTrue(self.match("/build/", "build/out.bin"))
        self.assertFalse(self.match("/build/", "src/build/out.bin"))
        self.assertTrue(self.match("docs/api", "docs/api/index.md"))
        self.assertFalse(self.match("docs/api", "web/docs/api/index.md"))

    def test_directory_prefix_owns_descendants(self) -> None:
        self.assertTrue(self.match("src", "src/a/b.py"))
        self.assertTrue(self.match("src/", "src/a/b.py"))
        self.assertFalse(self.match("src/", "src"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(self.match("docs/*", "docs/a.md"))
        self.assertFalse(self.match("docs/*", "docs/sub/a.md"))

    def test_wildcards(self) -> None:
        self.assertTrue(self.match("**/fixtures/**", "a/b/fixtures/x/y.json"))
        self.assertTrue(self.match("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(self.match("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(self.match("file?.txt", "file1.txt"))
        self.assertFalse(self.match("file?.txt", "file12.txt"))
        self.assertFalse(self.match("src/*.py", "src/pkg/a.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\nsrc/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_matters(self) -> None:
        rules = parse_codeowners("src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py",))
        self.assertEqual(match_rule(rules, "src/legacy/old.py").line, 2)

    def test_later_empty_rule_unowns(self) -> None:
        rules = parse_codeowners("* @all\nvendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())
        self.assertIsNone(match_rule([], "a.txt"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "no-at.example.com"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    def test_full_report(self) -> None:
        rules = parse_codeowners(
            "*.md @docs\n"
            "/src/ @core bad-handle\n"
            "src/gen/ @gen\n"
            "*.py @py\n"
            "/nothing/ @ghost\n"
            "scripts/ not-valid\n"
        )
        files = ["src/gen/a.py", "src/b.py", "src/c.txt", "README.md", "Makefile", "scripts/x.sh"]
        report = audit_ownership(rules, files)

        self.assertEqual(
            report.assignments,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "scripts/x.sh": (),
                "src/b.py": ("@py",),
                "src/c.txt": ("@core",),
                "src/gen/a.py": ("@py",),
            },
        )
        self.assertEqual(report.unowned, ("Makefile", "scripts/x.sh"))
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[2], "shadowed"), DeadRule(rules[4], "unmatched")),
        )
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "bad-handle"), InvalidOwner(6, "not-valid")),
        )
        self.assertEqual(report.owner_counts, {"@core": 1, "@docs": 1, "@py": 2})
        self.assertEqual(list(report.owner_counts), ["@core", "@docs", "@py"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_deterministic_regardless_of_input_order(self) -> None:
        rules = parse_codeowners("* @a @b\nlib/ @c\n")
        files = ["lib/x", "z", "a", "lib/y"]
        first = audit_ownership(rules, files)
        second = audit_ownership(rules, list(reversed(files)))
        self.assertEqual(first, second)
        self.assertEqual(first.owner_counts, {"@a": 2, "@b": 2, "@c": 2})
        self.assertEqual(first.coverage_percent, 100.0)

    def test_no_rules_means_everything_unowned(self) -> None:
        report = audit_ownership([], ["a.txt", "b/c.txt"])
        self.assertEqual(report.unowned, ("a.txt", "b/c.txt"))
        self.assertEqual(report.coverage_percent, 0.0)

    def test_empty_file_list(self) -> None:
        report = audit_ownership(parse_codeowners("* @a\n"), [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules[0].reason, "unmatched")


if __name__ == "__main__":
    unittest.main()
