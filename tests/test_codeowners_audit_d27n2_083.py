import unittest

from repo_ready.codeowners_audit_d27n2_083 import (
    audit_codeowners,
    parse_codeowners,
    resolve_owners,
)

TEXT = """# comment
*       @core
/docs/  @docs-team   # inline
*.py    @py
/src/*.py @src
docs/*  @org/docs
"""


class T(unittest.TestCase):
    def test_parse(self):
        rules = parse_codeowners(TEXT)
        self.assertEqual([r.line for r in rules], [2, 3, 4, 5, 6])
        self.assertEqual(rules[1].owners, ("@docs-team",))

    def test_precedence_last_wins(self):
        r = parse_codeowners(TEXT)
        self.assertEqual(resolve_owners(r, "a/b.py"), ("@py",))
        self.assertEqual(resolve_owners(r, "src/x.py"), ("@src",))
        self.assertEqual(resolve_owners(r, "README.md"), ("@core",))

    def test_anchored_vs_unanchored(self):
        r = parse_codeowners("*.py @a\n/top.py @b\nsub/x.py @c\n")
        self.assertEqual(resolve_owners(r, "deep/dir/top.py"), ("@a",))
        self.assertEqual(resolve_owners(r, "top.py"), ("@b",))
        self.assertEqual(resolve_owners(r, "sub/x.py"), ("@c",))
        self.assertEqual(resolve_owners(r, "other/sub/x.py"), ("@a",))
        r = parse_codeowners("docs/* @d\n")
        self.assertEqual(resolve_owners(r, "docs/a.md"), ("@d",))
        self.assertEqual(resolve_owners(r, "docs/a/b.md"), ())

    def test_dir_prefix_and_ownerless_rule(self):
        r = parse_codeowners("/docs/ @d\n/docs/private/\n")
        self.assertEqual(resolve_owners(r, "docs/a/b.md"), ("@d",))
        self.assertEqual(resolve_owners(r, "docs/private/x"), ())

    def test_audit(self):
        rules = parse_codeowners("*.md @a\n*.md @b\n/gone/ @c\n*.py bad\n/src/ @a @b\n")
        rep = audit_codeowners(rules, ["x.md", "src/y.py", "z.txt"])
        self.assertEqual(rep.unowned, ("z.txt",))
        self.assertEqual(
            [(d.rule.line, d.reason) for d in rep.dead_rules],
            [(1, "shadowed"), (3, "unmatched")],
        )
        self.assertEqual(rep.invalid_owners, ((4, "bad"),))
        self.assertEqual(rep.owner_counts, {"@a": 1, "@b": 2})
        self.assertEqual(rep.coverage_percent, 66.67)

    def test_empty(self):
        rep = audit_codeowners([], [])
        self.assertEqual(rep.coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
