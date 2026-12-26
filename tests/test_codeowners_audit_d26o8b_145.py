import unittest

from repo_ready.codeowners_audit_d26o8b_145 import (
    audit,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)

TEXT = """# comment
* @org/all
/docs/ @docs   # inline
*.py @py
/src/*.py @src
docs/ @late
"""


class TestCodeowners(unittest.TestCase):
    def test_parse_skips_comments(self):
        rules = parse_codeowners(TEXT)
        self.assertEqual([r.line for r in rules], [2, 3, 4, 5, 6])
        self.assertEqual(rules[1].owners, ("@docs",))

    def test_last_match_wins(self):
        rules = parse_codeowners(TEXT)
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@late",))
        self.assertEqual(resolve_owners(rules, "x/y.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/y.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "README"), ("@org/all",))

    def test_anchored_vs_unanchored(self):
        rules = parse_codeowners("/a.py @x\nb.py @y\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@x",))
        self.assertEqual(resolve_owners(rules, "d/a.py"), ())
        self.assertEqual(resolve_owners(rules, "d/b.py"), ("@y",))
        self.assertEqual(resolve_owners(rules, "b.py"), ("@y",))

    def test_star_does_not_cross_slash(self):
        rules = parse_codeowners("/src/*.py @s\n")
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@s",))
        self.assertEqual(resolve_owners(rules, "src/sub/a.py"), ())

    def test_double_star(self):
        rules = parse_codeowners("/a/**/z.txt @s\n")
        self.assertEqual(resolve_owners(rules, "a/z.txt"), ("@s",))
        self.assertEqual(resolve_owners(rules, "a/b/c/z.txt"), ("@s",))

    def test_dead_rules_unowned_and_coverage(self):
        text = "/lib/ @a\n*.md @b\n/lib/ @c\n"
        rep = audit(text, ["lib/x.py", "r.md", "other.txt"])
        self.assertEqual([r.line for r in rep.dead_rules], [1])
        self.assertEqual(rep.unowned, ["other.txt"])
        self.assertEqual(rep.owner_counts, {"@b": 1, "@c": 1})
        self.assertEqual(rep.coverage_percent, 66.67)

    def test_invalid_owners(self):
        rep = audit("* @ok bad @o/t a@b.co\n", ["f"])
        self.assertEqual(rep.invalid_owners, [(1, "bad")])
        self.assertTrue(is_valid_owner("@o/t"))

    def test_empty(self):
        rep = audit("", [])
        self.assertEqual(rep.coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
