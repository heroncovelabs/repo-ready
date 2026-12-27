import unittest

from repo_ready.codeowners_audit_d27o9a_069 import audit_coverage, effective_owners


class TestCodeownersAudit(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "# c\n* @a\n/src/ @b\n/src/x.py @c\n"
        self.assertEqual(effective_owners(text, "src/x.py"), ("@c",))
        self.assertEqual(effective_owners(text, "src/y.py"), ("@b",))
        self.assertEqual(effective_owners(text, "README"), ("@a",))

    def test_anchored_vs_unanchored(self) -> None:
        text = "/docs.md @a\n*.js @b\n"
        self.assertEqual(effective_owners(text, "docs.md"), ("@a",))
        self.assertEqual(effective_owners(text, "sub/docs.md"), ())
        self.assertEqual(effective_owners(text, "a/b/c.js"), ("@b",))

    def test_dead_rule_and_invalid_owner(self) -> None:
        text = "src/a.py @a\n* @b\nbad.txt nope\n"
        report = audit_coverage(text, ["src/a.py", "bad.txt"])
        self.assertEqual([i.line for i in report.dead_rules], [1])
        self.assertEqual([i.line for i in report.invalid_owners], [3])
        self.assertEqual(report.owner_counts, (("@b", 2),))

    def test_unowned_and_coverage(self) -> None:
        text = "*.py @a\n*.md @b\n"
        report = audit_coverage(text, ["x.py", "y.py", "r.md", "z.txt"])
        self.assertEqual(report.unowned, ("z.txt",))
        self.assertEqual(report.owner_counts, (("@a", 2), ("@b", 1)))
        self.assertEqual(report.coverage_percent, 75.0)

    def test_empty(self) -> None:
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
