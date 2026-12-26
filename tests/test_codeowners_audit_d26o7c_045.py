import unittest

from repo_ready.codeowners_audit_d26o7c_045 import (
    SHADOWED,
    UNMATCHED,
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
            "# heading\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n\\#notes @me\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
            ),
        )
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "not-an-email@", "@a--b"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_earlier_rule_does_not_override_later(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@py",))

    def test_anchored_vs_unanchored(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "pkg/build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build/ @b\n", "pkg/build/out.o"), ())
        self.assertEqual(owners_of("/build/ @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("docs/api @d\n", "docs/api/index.md"), ("@d",))
        self.assertEqual(owners_of("docs/api @d\n", "site/docs/api/index.md"), ())

    def test_directory_prefix_and_globs(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/guide.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/deep/guide.md"), ())
        self.assertEqual(owners_of("docs/** @d\n", "docs/deep/guide.md"), ("@d",))
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x.log"), ("@l",))
        self.assertEqual(owners_of("file?.txt @f\n", "dir/file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "dir/file10.txt"), ())
        self.assertEqual(owners_of("src/*.py @s\n", "src/pkg/mod.py"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("config/ @c\n", "config"), ())
        self.assertEqual(owners_of("config @c\n", "config"), ("@c",))


class TestAudit(unittest.TestCase):
    FILES = ["src/app.py", "src/util.py", "docs/guide.md", "README.md", "scripts/run.sh"]

    def test_unowned_counts_and_coverage(self) -> None:
        report = audit_coverage("*.py @py\ndocs/ @docs @py\n", self.FILES)
        self.assertEqual(report.unowned, ("README.md", "scripts/run.sh"))
        self.assertEqual(report.owner_counts, (("@py", 3), ("@docs", 1)))
        self.assertEqual(report.coverage_percent, 60.0)
        self.assertEqual(dict(report.assignments)["docs/guide.md"], ("@docs", "@py"))

    def test_rule_without_owners_unassigns(self) -> None:
        report = audit_coverage("* @all\n/src/util.py\n", self.FILES)
        self.assertEqual(report.unowned, ("src/util.py",))
        self.assertEqual(report.coverage_percent, 80.0)

    def test_dead_rules(self) -> None:
        content = "*.py @old\n/src/ @src\n*.go @go\n* @all\n"
        report = audit_coverage(content, self.FILES)
        rules = parse_codeowners(content)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], SHADOWED, (4,)),
                DeadRule(rules[1], SHADOWED, (4,)),
                DeadRule(rules[2], UNMATCHED),
            ),
        )
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.coverage_percent, 100.0)

    def test_invalid_owners_reported_and_dropped(self) -> None:
        report = audit_coverage("* @all bogus\ndocs/ not-a-handle\n", self.FILES)
        self.assertEqual(
            report.invalid_owners, (InvalidOwner(1, "bogus"), InvalidOwner(2, "not-a-handle"))
        )
        self.assertEqual(report.unowned, ("docs/guide.md",))
        self.assertEqual(report.owner_counts, (("@all", 4),))

    def test_deterministic_and_deduplicated(self) -> None:
        content = "*.py @b @a\n*.md @a\n"
        first = audit_coverage(content, self.FILES + ["src/app.py"])
        second = audit_coverage(content, list(reversed(self.FILES)))
        self.assertEqual(first, second)
        self.assertEqual(first.total, 5)
        self.assertEqual(first.owner_counts, (("@a", 4), ("@b", 2)))
        self.assertEqual(
            first.to_dict(),
            {
                "total": 5,
                "coverage_percent": 80.0,
                "owners": {"@a": 4, "@b": 2},
                "unowned": ["scripts/run.sh"],
                "dead_rules": [],
                "invalid_owners": [],
            },
        )

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(parse_codeowners("* @all")[0], UNMATCHED),))


if __name__ == "__main__":
    unittest.main()
