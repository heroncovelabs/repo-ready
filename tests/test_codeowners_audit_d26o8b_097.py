import unittest

from repo_ready.codeowners_audit_d26o8b_097 import (
    audit_coverage,
    parse_codeowners,
    resolve_owners,
)

CONTENT = """# comment
* @org/all
/docs/ @docs
*.py @py  # trailing
/src/*.py @src
"""
FILES = ["README.md", "docs/a.md", "x/y.py", "src/m.py", "src/sub/n.py"]


class TestCoverage(unittest.TestCase):
    def test_last_match_wins(self):
        rules = parse_codeowners(CONTENT)
        self.assertEqual(resolve_owners(rules, "src/m.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "src/sub/n.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@docs",))

    def test_anchored_vs_unanchored(self):
        rules = parse_codeowners("*.py @a\n/top.py @b\n")
        self.assertEqual(resolve_owners(rules, "deep/top.py"), ("@a",))
        self.assertEqual(resolve_owners(rules, "top.py"), ("@b",))

    def test_unowned_and_counts(self):
        r = audit_coverage("docs/ @d\n*.py @p\n", FILES)
        self.assertEqual(r.unowned, ("README.md",))
        self.assertEqual(r.owner_counts, (("@p", 3), ("@d", 1)))
        self.assertEqual(r.coverage_percent, 80.0)

    def test_dead_rule_and_invalid_owner(self):
        r = audit_coverage("*.py @a\n*.py @b\n/docs/ bad\n", FILES)
        self.assertEqual(r.dead_rules, (1,))
        self.assertEqual(r.invalid_owner_lines, (3,))

    def test_empty(self):
        r = audit_coverage("", [])
        self.assertEqual(r.coverage_percent, 100.0)
        self.assertEqual(r.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
