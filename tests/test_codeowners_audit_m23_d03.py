import unittest

from repo_ready.codeowners_audit_m23_d03 import (
    audit_coverage,
    parse_codeowners,
    resolve_owners,
)


class TestCodeownersAudit(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("# c\n* @a\n/docs/ @b\n")
        self.assertEqual(resolve_owners(rules, "docs/x.md"), ("@b",))
        self.assertEqual(resolve_owners(rules, "x.md"), ("@a",))

    def test_anchored_vs_unanchored(self) -> None:
        rules = parse_codeowners("/a.py @a\nb.py @b\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@a",))
        self.assertEqual(resolve_owners(rules, "sub/a.py"), ())
        self.assertEqual(resolve_owners(rules, "sub/b.py"), ("@b",))

    def test_dead_rule_and_unowned(self) -> None:
        rep = audit_coverage("*.py @a\n* @b\n", ["x.py", "y.txt"])
        self.assertEqual(rep.dead_rules, (1,))
        rep = audit_coverage("*.py @a\n", ["x.py", "y.txt"])
        self.assertEqual(rep.unowned, ("y.txt",))
        self.assertEqual(rep.coverage_percent, 50.0)
        self.assertEqual(rep.owner_counts, (("@a", 1),))

    def test_invalid_owner(self) -> None:
        rep = audit_coverage("* bad\n", ["x"])
        self.assertEqual(rep.invalid_owners, ((1, "bad"),))
        self.assertEqual(rep.unowned, ("x",))

    def test_counts_deterministic(self) -> None:
        rep = audit_coverage("* @b @a\n", ["z", "y"])
        self.assertEqual(rep.owner_counts, (("@a", 2), ("@b", 2)))


if __name__ == "__main__":
    unittest.main()
