import unittest

from repo_ready.codeowners_audit_m23_d03 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestCodeownersAudit(unittest.TestCase):
    def test_parse_comments(self) -> None:
        rules = parse_codeowners("# c\n\n*.py @a # trailing\n/docs/ @b @c\n")
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules],
                         [(3, "*.py", ("@a",)), (4, "/docs/", ("@b", "@c"))])

    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @a\n*.py @b\nsrc/ @c\n")
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@c",))
        self.assertEqual(resolve_owners(rules, "x.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "README"), ("@a",))

    def test_anchored_vs_unanchored(self) -> None:
        rules = parse_codeowners("docs @a\n/top.md @b\nsub/dir @c\n")
        self.assertEqual(resolve_owners(rules, "x/docs/y.md"), ("@a",))
        self.assertEqual(resolve_owners(rules, "top.md"), ("@b",))
        self.assertEqual(resolve_owners(rules, "x/top.md"), ())
        self.assertEqual(resolve_owners(rules, "sub/dir/f"), ("@c",))
        self.assertEqual(resolve_owners(rules, "x/sub/dir/f"), ())

    def test_wildcards(self) -> None:
        rules = parse_codeowners("docs/* @a\n/a/**/z.txt @b\n")
        self.assertEqual(resolve_owners(rules, "docs/f.md"), ("@a",))
        self.assertEqual(resolve_owners(rules, "docs/s/f.md"), ())
        self.assertEqual(resolve_owners(rules, "a/z.txt"), ("@b",))
        self.assertEqual(resolve_owners(rules, "a/b/c/z.txt"), ("@b",))

    def test_audit(self) -> None:
        text = "* @a\n*.py @b\n*.py @c\nbad @@x\nlib/ @d\n"
        rep = audit_codeowners(text, ["a.py", "b.md", "lib/x.py"])
        self.assertEqual(rep.unowned_files, [])
        self.assertEqual(rep.owner_counts, {"@a": 1, "@c": 1, "@d": 1})
        kinds = [(i.kind, i.line) for i in rep.issues]
        self.assertIn(("shadowed", 2), kinds)
        self.assertIn(("invalid-owner", 4), kinds)
        self.assertNotIn(("shadowed", 3), kinds)

    def test_unowned_and_coverage(self) -> None:
        rep = audit_codeowners("src/ @a\nsrc/gen/\n", ["src/a.py", "src/gen/g.py", "z", "y"])
        self.assertEqual(rep.unowned_files, ["src/gen/g.py", "y", "z"])
        self.assertEqual(rep.coverage_percent, 25.0)
        self.assertEqual(audit_codeowners("", []).coverage_percent, 100.0)

    def test_valid_owner(self) -> None:
        self.assertTrue(is_valid_owner("@org/team"))
        self.assertTrue(is_valid_owner("a@b.com"))
        self.assertFalse(is_valid_owner("plain"))
        self.assertFalse(is_valid_owner("@bad-"))


if __name__ == "__main__":
    unittest.main()
