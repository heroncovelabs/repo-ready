import unittest

from repo_ready.codeowners_audit_d25o6b_072 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
    parse_codeowners,
)

FILES = [
    "README.md",
    "src/app.py",
    "src/lib/util.py",
    "docs/guide.md",
    "docs/api/index.md",
    "build/out.bin",
]


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_ignored(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\n/docs/ @docs\n")
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [
            (3, "*.py", ("@py",)),
            (4, "/docs/", ("@docs",)),
        ])


class TestEffectiveOwners(unittest.TestCase):
    def owners(self, content: str) -> dict[str, tuple[str, ...]]:
        return effective_owners(parse_codeowners(content), FILES)

    def test_last_match_wins(self) -> None:
        owners = self.owners("* @default\n*.py @py\nsrc/lib/ @lib\n")
        self.assertEqual(owners["README.md"], ("@default",))
        self.assertEqual(owners["src/app.py"], ("@py",))
        self.assertEqual(owners["src/lib/util.py"], ("@lib",))

    def test_earlier_rule_loses_when_reordered(self) -> None:
        owners = self.owners("src/lib/ @lib\n*.py @py\n* @default\n")
        self.assertEqual(set(owners.values()), {("@default",)})

    def test_anchored_vs_unanchored_patterns(self) -> None:
        anchored = self.owners("/api/ @api\n")
        unanchored = self.owners("api/ @api\n")
        self.assertEqual(anchored["docs/api/index.md"], ())
        self.assertEqual(unanchored["docs/api/index.md"], ("@api",))

    def test_directory_prefix_and_globs(self) -> None:
        owners = self.owners("docs/* @flat\nsrc/**/*.py @deep\n")
        self.assertEqual(owners["docs/guide.md"], ("@flat",))
        self.assertEqual(owners["docs/api/index.md"], ())
        self.assertEqual(owners["src/lib/util.py"], ("@deep",))

    def test_result_is_sorted_and_deduplicated(self) -> None:
        owners = effective_owners(parse_codeowners("* @a\n"), ["b.txt", "a.txt", "./b.txt"])
        self.assertEqual(list(owners), ["a.txt", "b.txt"])


class TestAuditCoverage(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("/src/ @dev\ndocs/ @docs\n/build/\n", FILES)
        self.assertEqual(report.unowned, ("README.md", "build/out.bin"))
        self.assertEqual(report.owned, 4)
        self.assertEqual(report.coverage_percent, 66.67)

    def test_owner_counts_are_deterministic(self) -> None:
        report = audit_coverage("* @b @a\n*.py @py @a\n", FILES)
        self.assertEqual(report.owner_counts, (("@a", 6), ("@b", 4), ("@py", 2)))

    def test_dead_rules(self) -> None:
        content = "*.py @py\nsrc/ @src\n*.rs @rust\n"
        report = audit_coverage(content, FILES)
        self.assertEqual(report.dead_rules, (
            DeadRule(1, "*.py", "shadowed", (2,)),
            DeadRule(3, "*.rs", "no-match"),
        ))

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @ok\nsrc/ @bad! not-an-owner\n", FILES)
        self.assertEqual(report.invalid_owners, (
            InvalidOwner(2, "src/", "@bad!"),
            InvalidOwner(2, "src/", "not-an-owner"),
        ))
        # GitHub ignores the invalid line, so the fallback rule still applies.
        self.assertEqual(dict(report.file_owners)["src/app.py"], ("@ok",))

    def test_empty_repository_is_fully_covered(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "no-match"),))


if __name__ == "__main__":
    unittest.main()
