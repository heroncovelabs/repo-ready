import unittest

from repo_ready.codeowners_audit_d27o9b_157 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestCodeownersAudit(unittest.TestCase):
    def test_comments_and_precedence(self) -> None:
        rules = parse_codeowners("# c\n* @a\n\ndocs/ @b # trailing\n*.md @c\n")
        self.assertEqual(len(rules), 3)
        self.assertEqual(resolve_owners(rules, "x.py"), ("@a",))
        self.assertEqual(resolve_owners(rules, "docs/x.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "docs/x.md"), ("@c",))

    def test_anchored_vs_unanchored(self) -> None:
        rules = parse_codeowners("/build.sh @a\nlib.py @b\nsrc/*.js @c\n")
        self.assertEqual(resolve_owners(rules, "build.sh"), ("@a",))
        self.assertEqual(resolve_owners(rules, "x/build.sh"), ())
        self.assertEqual(resolve_owners(rules, "x/y/lib.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "src/a.js"), ("@c",))
        self.assertEqual(resolve_owners(rules, "src/d/a.js"), ())
        self.assertEqual(resolve_owners(rules, "a/src/a.js"), ())

    def test_audit(self) -> None:
        text = "docs/ @a\n/docs/ @b\n/src/ not-valid\n/src/x.py @a @b\n"
        rep = audit_codeowners(text, ["docs/a.md", "src/x.py", "src/y.py", "README"])
        self.assertEqual(rep.unowned, ("README", "src/y.py"))
        self.assertEqual(rep.owner_counts, {"@a": 1, "@b": 2})
        self.assertEqual(rep.coverage_percent, 50.0)
        kinds = [(i.kind, i.line) for i in rep.issues]
        self.assertIn(("dead-rule", 1), kinds)
        self.assertIn(("invalid-owner", 3), kinds)

    def test_owner_validity(self) -> None:
        self.assertTrue(is_valid_owner("@org/team"))
        self.assertTrue(is_valid_owner("a@b.com"))
        self.assertFalse(is_valid_owner("bad"))
        self.assertFalse(is_valid_owner("@-x"))

    def test_empty(self) -> None:
        self.assertEqual(audit_codeowners("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
