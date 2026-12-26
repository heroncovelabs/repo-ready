import unittest

from repo_ready.codeowners_audit_d26o8b_169 import (
    audit,
    matches,
    parse_codeowners,
    resolve_owners,
)


class TestCodeownersAudit(unittest.TestCase):
    def test_parse_comments(self) -> None:
        rules = parse_codeowners("# c\n\n*.py @a # trailing\n/docs/ @b @org/t\n")
        self.assertEqual([r.pattern for r in rules], ["*.py", "/docs/"])
        self.assertEqual(rules[0].owners, ("@a",))
        self.assertEqual(rules[1].line, 4)

    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @a\n/src/ @b\n*.md @c\n")
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "src/r.md"), ("@c",))
        self.assertEqual(resolve_owners(rules, "z.py"), ("@a",))

    def test_anchored_vs_unanchored(self) -> None:
        self.assertTrue(matches("*.py", "a/b/c.py"))
        self.assertTrue(matches("/a.py", "a.py"))
        self.assertFalse(matches("/a.py", "x/a.py"))
        self.assertTrue(matches("a.py", "x/a.py"))
        self.assertTrue(matches("docs/*.md", "docs/a.md"))
        self.assertFalse(matches("docs/*.md", "x/docs/a.md"))
        self.assertFalse(matches("docs/*.md", "docs/sub/a.md"))
        self.assertTrue(matches("build/", "x/build/o.bin"))
        self.assertFalse(matches("build/", "build"))
        self.assertTrue(matches("a/**/z", "a/b/c/z"))
        self.assertTrue(matches("a/**/z", "a/z"))
        self.assertFalse(matches("*.py", "a.pyc"))

    def test_dead_rules_and_unowned(self) -> None:
        rules = parse_codeowners("/src/a.py @a\n/src/ @b\n/nothing/ @c\n")
        rep = audit(rules, ["src/a.py", "src/b.py", "README.md"])
        self.assertEqual([r.line for r in rep.dead_rules], [1])
        self.assertEqual([r.line for r in rep.unmatched_rules], [3])
        self.assertEqual(rep.unowned, ["README.md"])
        self.assertEqual(rep.owner_counts, {"@b": 2})
        self.assertEqual(rep.coverage_percent, 66.67)

    def test_invalid_owners_and_empty_owner_rule(self) -> None:
        rules = parse_codeowners("* @ok bad @-x a@b.io @o/t\n/x/\n")
        rep = audit(rules, ["x/f", "g"])
        self.assertEqual(rep.invalid_owners, [(1, "bad"), (1, "@-x")])
        self.assertEqual(rep.unowned, ["x/f"])
        self.assertEqual(audit([], []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
