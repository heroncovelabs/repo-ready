import unittest

from repo_ready.codeowners_audit_m23_d03 import audit_coverage, effective_owners

FILES = ["README.md", "src/a.py", "src/sub/b.py", "docs/x.md", "docs/deep/y.md", "lib/src/c.py"]


class TestCodeownersAudit(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        owners = effective_owners("* @all\nsrc/ @src\n*.py @py\n", FILES)
        self.assertEqual(owners["src/a.py"], ("@py",))
        self.assertEqual(owners["README.md"], ("@all",))
        self.assertEqual(owners["docs/x.md"], ("@all",))

    def test_anchored_vs_unanchored(self) -> None:
        paths = ["src/a.py", "lib/src/c.py"]
        owners = effective_owners("/src/ @root\nsrc/ @any\n", paths)
        self.assertEqual(owners["lib/src/c.py"], ("@any",))
        owners = effective_owners("/src/ @root\n", paths)
        self.assertEqual(owners["src/a.py"], ("@root",))
        self.assertEqual(owners["lib/src/c.py"], ())

    def test_dead_rule(self) -> None:
        report = audit_coverage("*.md @docs\n* @all\ndocs/ @d\n", FILES)
        self.assertEqual([i.line for i in report.dead_rules], [1])

    def test_unowned_and_coverage(self) -> None:
        report = audit_coverage("docs/ @d\n", FILES)
        self.assertEqual(report.unowned, ("README.md", "lib/src/c.py", "src/a.py", "src/sub/b.py"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_invalid_owner_and_counts(self) -> None:
        report = audit_coverage("# c\n*.md @a\ndocs/ @b @a\nsrc/ not-an-owner\n", FILES)
        self.assertEqual([i.line for i in report.invalid_owners], [4])
        self.assertEqual(report.owner_counts, (("@a", 3), ("@b", 2)))

    def test_empty_is_full_coverage(self) -> None:
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
