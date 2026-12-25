import unittest

from repo_ready.codeowners_audit_d24e1_163 import (
    audit_codeowners,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


class TestCodeownersAudit(unittest.TestCase):
    def test_parse_skips_comments(self) -> None:
        rules = parse_codeowners("# c\n\n*.py @a # tail\n/docs/ @b @c\n")
        self.assertEqual([r.pattern for r in rules], ["*.py", "/docs/"])
        self.assertEqual(rules[0].owners, ("@a",))
        self.assertEqual(rules[1].line, 4)

    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @a\n*.py @b\n")
        self.assertEqual(resolve_owners(rules, "x/y.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "x/y.md"), ("@a",))

    def test_anchored_vs_unanchored(self) -> None:
        self.assertTrue(pattern_matches("README.md", "a/b/README.md"))
        self.assertFalse(pattern_matches("/README.md", "a/README.md"))
        self.assertTrue(pattern_matches("/README.md", "README.md"))
        self.assertFalse(pattern_matches("docs/*.md", "x/docs/a.md"))
        self.assertTrue(pattern_matches("docs/", "x/docs/a/b.md"))
        self.assertTrue(pattern_matches("src/**/t.py", "src/t.py"))

    def test_audit_dead_unowned_invalid(self) -> None:
        text = "*.py @a\n*.py @b\ndocs/ bad\n"
        report = audit_codeowners(text, ["a.py", "docs/x.md", "z.txt"])
        self.assertEqual([r.line for r in report.dead_rules], [1])
        self.assertEqual(report.unowned, ("z.txt",))
        self.assertEqual(report.invalid_owners, ((3, "bad"),))
        self.assertEqual(report.owner_counts, {"@b": 1, "bad": 1})
        self.assertEqual(report.coverage_percent, 66.67)


if __name__ == "__main__":
    unittest.main()
