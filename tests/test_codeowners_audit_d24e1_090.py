import unittest

from repo_ready.codeowners_audit_d24e1_090 import (
    audit,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blanks(self) -> None:
        rules = parse_codeowners("# hi\n\n*.py @a # trailing\n/docs/ @b @org/t\n")
        self.assertEqual([r.pattern for r in rules], ["*.py", "/docs/"])
        self.assertEqual(rules[0].owners, ("@a",))
        self.assertEqual(rules[1].owners, ("@b", "@org/t"))
        self.assertEqual(rules[1].line, 4)


class TestMatch(unittest.TestCase):
    def test_unanchored_matches_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.py", "a/b/c.py"))
        self.assertTrue(match_pattern("c.py", "a/c.py"))

    def test_anchored(self) -> None:
        self.assertTrue(match_pattern("/c.py", "c.py"))
        self.assertFalse(match_pattern("/c.py", "a/c.py"))
        self.assertFalse(match_pattern("src/c.py", "x/src/c.py"))
        self.assertTrue(match_pattern("src/*.py", "src/c.py"))
        self.assertFalse(match_pattern("src/*.py", "src/d/c.py"))

    def test_directory(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b.md"))
        self.assertTrue(match_pattern("/docs", "docs/a.md"))
        self.assertFalse(match_pattern("docs/", "docs"))
        self.assertTrue(match_pattern("docs/", "x/docs/a.md"))

    def test_double_star(self) -> None:
        self.assertTrue(match_pattern("src/**/x.py", "src/x.py"))
        self.assertTrue(match_pattern("src/**/x.py", "src/a/b/x.py"))
        self.assertTrue(match_pattern("/src/**", "src/a/b"))
        self.assertFalse(match_pattern("?.py", "ab.py"))


TEXT = "* @all\n*.py @py\n/docs/ @docs\n/docs/api/ @api\n/old/ @gone\n/old/ @bad--x\n"


class TestAudit(unittest.TestCase):
    def test_precedence_last_wins(self) -> None:
        rules = parse_codeowners(TEXT)
        self.assertEqual(resolve_owners(rules, "a/b.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "docs/api/x.md"), ("@api",))
        self.assertEqual(resolve_owners(rules, "README"), ("@all",))
        two = parse_codeowners("*.py @a\n* @b\n")
        self.assertEqual(resolve_owners(two, "x.py"), ("@b",))

    def test_unowned_and_coverage(self) -> None:
        rules = parse_codeowners("/src/ @a\n/lib/ @b\n")
        rep = audit(rules, ["src/a", "lib/b", "README", "src/c"])
        self.assertEqual(rep.unowned, ["README"])
        self.assertEqual(rep.coverage_percent, 75.0)
        self.assertEqual(rep.owner_counts, {"@a": 2, "@b": 1})

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(TEXT)
        rep = audit(rules, ["a.py", "docs/x.md", "old/f"])
        self.assertEqual([r.line for r in rep.dead_rules], [1, 4, 5])

    def test_invalid_owners(self) -> None:
        rules = parse_codeowners(TEXT + "x nobody\n")
        rep = audit(rules, [])
        self.assertEqual(rep.invalid_owners, [(6, "@bad--x"), (7, "nobody")])
        self.assertTrue(is_valid_owner("a@b.com"))
        self.assertTrue(is_valid_owner("@org/team-1"))

    def test_empty_and_deterministic(self) -> None:
        self.assertEqual(audit([], []).coverage_percent, 100.0)
        rules = parse_codeowners("* @b @a\n")
        r1 = audit(rules, ["z", "a"])
        r2 = audit(rules, ["a", "z"])
        self.assertEqual(r1, r2)
        self.assertEqual(list(r1.owner_counts), ["@a", "@b"])


if __name__ == "__main__":
    unittest.main()
