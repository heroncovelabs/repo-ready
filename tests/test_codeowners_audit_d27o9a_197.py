import unittest

from repo_ready.codeowners_audit_d27o9a_197 import (
    audit_codeowners,
    parse_codeowners,
    resolve_owners,
)

TEXT = """# comment
* @org/all
/docs/ @docs  # trailing
*.py @py
/src/*.py @root-src
docs/api.md @api
bad @@x
"""


class TestCodeowners(unittest.TestCase):
    def setUp(self):
        self.rules = parse_codeowners(TEXT)

    def test_parse_skips_comments(self):
        self.assertEqual(len(self.rules), 6)
        self.assertEqual(self.rules[1].owners, ("@docs",))

    def test_last_match_wins(self):
        self.assertEqual(resolve_owners(self.rules, "docs/api.md"), ("@api",))
        self.assertEqual(resolve_owners(self.rules, "docs/x.md"), ("@docs",))
        self.assertEqual(resolve_owners(self.rules, "README"), ("@org/all",))

    def test_anchored_vs_unanchored(self):
        self.assertEqual(resolve_owners(self.rules, "src/a.py"), ("@root-src",))
        self.assertEqual(resolve_owners(self.rules, "lib/src/a.py"), ("@py",))
        self.assertEqual(resolve_owners(self.rules, "src/sub/a.py"), ("@py",))

    def test_dead_rules_and_invalid(self):
        text = "*.py @a\n*.py @b\n/nothing/ @c\nx @@bad\n"
        a = audit_codeowners(text, ["m.py"])
        self.assertEqual([r.line for r in a.shadowed_rules], [1])
        self.assertEqual([r.line for r in a.unmatched_rules], [3, 4])
        self.assertEqual(a.invalid_owners, ((4, "@@bad"),))

    def test_unowned_and_coverage(self):
        a = audit_codeowners("/a/ @x\n", ["a/1", "a/2", "b/3", "c/4"])
        self.assertEqual(a.unowned, ("b/3", "c/4"))
        self.assertEqual(a.coverage_percent, 50.0)
        self.assertEqual(a.owner_counts, {"@x": 2})

    def test_empty(self):
        self.assertEqual(audit_codeowners("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
