import unittest

from repo_ready.codeowners_audit_d26o8a_057 import (
    CodeownersRule,
    InvalidOwner,
    audit_coverage,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_comments_directories_and_globs(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\ndocs/ @org/docs\n")
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "docs/", ("@org/docs",)),
            ),
        )
        self.assertEqual(owners_of("docs/ @docs\n", "docs/guide/intro.md"), ("@docs",))
        self.assertEqual(owners_of("src/*.py @py\n", "src/app.py"), ("@py",))
        self.assertEqual(owners_of("src/*.py @py\n", "src/pkg/app.py"), ())
        self.assertEqual(owners_of("src/**/*.py @py\n", "src/pkg/app.py"), ("@py",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(owners_of("*.py @py\n* @all\n", "src/app.py"), ("@all",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())


class TestAnchoring(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @ci\n", "pkg/build/out.txt"), ("@ci",))
        self.assertEqual(owners_of("*.md @docs\n", "a/b/c.md"), ("@docs",))

    def test_anchored_matches_only_from_root(self) -> None:
        self.assertEqual(owners_of("/build/ @ci\n", "build/out.txt"), ("@ci",))
        self.assertEqual(owners_of("/build/ @ci\n", "pkg/build/out.txt"), ())
        self.assertEqual(owners_of("docs/api @docs\n", "sub/docs/api/x.md"), ())


class TestAuditCoverage(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.py @py\n"
        "/src/ @core\n"
        "docs/ @org/docs\n"
        "*.md @not_valid!\n"
        "README.md dev@example.com\n"
    )
    FILES = ["src/app.py", "src/util.py", "docs/a.md", "README.md", "setup.cfg", "src/app.py"]

    def test_effective_owners_and_unowned(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.owners,
            (
                ("README.md", ("dev@example.com",)),
                ("docs/a.md", ("@org/docs",)),
                ("setup.cfg", ()),
                ("src/app.py", ("@core",)),
                ("src/util.py", ("@core",)),
            ),
        )
        self.assertEqual(report.unowned, ("setup.cfg",))

    def test_dead_rules(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.dead_rules, (CodeownersRule(2, "*.py", ("@py",)),))

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(5, "@not_valid!"),))

    def test_counts_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.owner_file_counts,
            (("@core", 2), ("@org/docs", 1), ("dev@example.com", 1)),
        )
        self.assertEqual(report.coverage_percent, 80.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            audit_coverage(self.CONTENT, self.FILES),
            audit_coverage(self.CONTENT, reversed(self.FILES)),
        )

    def test_rounding_and_empty_file_list(self) -> None:
        report = audit_coverage("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(report.unowned, ("b", "c"))
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
