import unittest

from repo_ready.codeowners_audit_d26o7a_133 import audit, parse_codeowners, resolve_owners

TEXT = """
# comment
* @org/all
/docs/ @docs   # trailing
*.py @py
/src/*.py @core
"""


class TestCodeowners(unittest.TestCase):
    def test_parse_skips_comments(self):
        rules = parse_codeowners(TEXT)
        self.assertEqual([r.pattern for r in rules], ["*", "/docs/", "*.py", "/src/*.py"])
        self.assertEqual(rules[1].owners, ("@docs",))

    def test_last_match_wins(self):
        rules = parse_codeowners(TEXT)
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@core",))
        self.assertEqual(resolve_owners(rules, "lib/a.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@org/all",))

    def test_anchored_vs_unanchored(self):
        rules = parse_codeowners("/a.txt @x\nb.txt @y\n")
        self.assertEqual(resolve_owners(rules, "a.txt"), ("@x",))
        self.assertEqual(resolve_owners(rules, "d/a.txt"), ())
        self.assertEqual(resolve_owners(rules, "d/e/b.txt"), ("@y",))

    def test_directory_prefix(self):
        rules = parse_codeowners("/docs/ @d\n")
        self.assertEqual(resolve_owners(rules, "docs/x/y.md"), ("@d",))
        self.assertEqual(resolve_owners(rules, "other/docs/y.md"), ())

    def test_dead_rule_and_unowned(self):
        text = "*.md @a\n*.md @b\n/src/ @c\n"
        rep = audit(text, ["x.md", "src/m.py", "z.txt"])
        self.assertEqual([r.line for r in rep.dead_rules], [1])
        self.assertEqual(rep.unowned, ("z.txt",))
        self.assertEqual(rep.owner_counts, {"@b": 1, "@c": 1})
        self.assertAlmostEqual(rep.coverage_percent, 66.67)

    def test_invalid_owner(self):
        rep = audit("* nobody @ok @o/t a@b.io\n", ["f"])
        self.assertEqual(rep.invalid_owners, ((1, "nobody"),))

    def test_empty(self):
        self.assertEqual(audit("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
