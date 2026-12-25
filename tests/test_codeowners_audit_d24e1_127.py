import unittest

from repo_ready.codeowners_audit_d24e1_127 import (
    audit,
    find_dead_rules,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)

TEXT = """# header
* @org/all
docs/ @docs   # trailing comment
*.py @py
/src/*.py @core
"""


class TestCodeownersAudit(unittest.TestCase):
    def test_parse_skips_comments(self) -> None:
        rules = parse_codeowners(TEXT)
        self.assertEqual([r.line for r in rules], [2, 3, 4, 5])
        self.assertEqual(rules[1].owners, ("@docs",))

    def test_last_match_wins(self) -> None:
        rules = parse_codeowners(TEXT)
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@core",))
        self.assertEqual(resolve_owners(rules, "lib/a.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@org/all",))

    def test_anchored_vs_unanchored(self) -> None:
        self.assertTrue(pattern_matches("*.py", "a/b/c.py"))
        self.assertTrue(pattern_matches("/src/*.py", "src/x.py"))
        self.assertFalse(pattern_matches("/src/*.py", "lib/src/x.py"))
        self.assertFalse(pattern_matches("/src/*.py", "src/sub/x.py"))
        self.assertTrue(pattern_matches("docs/", "a/docs/x.md"))
        self.assertTrue(pattern_matches("docs", "a/docs/x.md"))
        self.assertFalse(pattern_matches("/docs", "a/docs/x.md"))
        self.assertTrue(pattern_matches("**/x.md", "x.md"))
        self.assertTrue(pattern_matches("src/**", "src/a/b.c"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners("*.py @a\n*.py @b\n*.md @c\n*.rs @d\n")
        dead = find_dead_rules(rules, ["x.py", "y.md"])
        self.assertEqual([r.line for r in dead], [1, 4])

    def test_unowned_and_counts(self) -> None:
        report = audit("*.py @a\nb.py\n", ["a.py", "b.py", "c.txt", "d.py"])
        self.assertEqual(report.unowned_files, ("b.py", "c.txt"))
        self.assertEqual(report.owner_counts, {"@a": 2})
        self.assertEqual(report.coverage_percent, 50.0)

    def test_invalid_owners(self) -> None:
        self.assertTrue(is_valid_owner("@org/team"))
        self.assertTrue(is_valid_owner("a@b.com"))
        self.assertFalse(is_valid_owner("bob"))
        report = audit("* bob @ok\n", ["f"])
        self.assertEqual(report.invalid_owners, ((1, "bob"),))

    def test_empty(self) -> None:
        self.assertEqual(audit("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
