import unittest

from repo_ready.codeowners_audit_m23_a03 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestCodeownersAudit(unittest.TestCase):
    def test_parse_comments(self) -> None:
        rules = parse_codeowners("# c\n\n*.py @a # trailing\ndocs/ @b @org/t\n")
        self.assertEqual([r.pattern for r in rules], ["*.py", "docs/"])
        self.assertEqual(rules[0].owners, ("@a",))
        self.assertEqual(rules[1].line, 4)

    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @a\n*.py @b\nsrc/ @c\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@a",))
        self.assertEqual(resolve_owners(rules, "x/y.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "src/y.py"), ("@c",))

    def test_anchored_vs_unanchored(self) -> None:
        rules = parse_codeowners("/docs/a.md @a\nb.md @b\nsub/c.md @c\n")
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@a",))
        self.assertEqual(resolve_owners(rules, "x/docs/a.md"), ())
        self.assertEqual(resolve_owners(rules, "x/y/b.md"), ("@b",))
        self.assertEqual(resolve_owners(rules, "sub/c.md"), ("@c",))
        self.assertEqual(resolve_owners(rules, "x/sub/c.md"), ())

    def test_wildcards(self) -> None:
        rules = parse_codeowners("docs/* @a\napps/**/x.js @b\n")
        self.assertEqual(resolve_owners(rules, "docs/f.md"), ("@a",))
        self.assertEqual(resolve_owners(rules, "docs/d/f.md"), ())
        self.assertEqual(resolve_owners(rules, "apps/x.js"), ("@b",))
        self.assertEqual(resolve_owners(rules, "apps/a/b/x.js"), ("@b",))

    def test_dead_rule_and_invalid_owner(self) -> None:
        text = "*.py @a\n* @b\nbad.md not-a-handle\n"
        rep = audit_codeowners(text, ["a.py", "b.txt", "bad.md"])
        self.assertEqual([r.line for r in rep.shadowed_rules], [1])
        self.assertEqual([r.line for r in rep.invalid_owner_rules], [3])
        self.assertEqual({i.kind for i in rep.issues}, {"shadowed", "invalid-owner"})

    def test_unowned_and_counts(self) -> None:
        rep = audit_codeowners("src/ @a\nsrc/gen/ \n", ["src/a.py", "src/gen/x", "README", "z"])
        self.assertEqual(rep.unowned, ("README", "src/gen/x", "z"))
        self.assertEqual(rep.owner_counts, (("@a", 1),))
        self.assertEqual(rep.coverage_percent, 25.0)

    def test_empty_files(self) -> None:
        self.assertEqual(audit_codeowners("* @a", []).coverage_percent, 100.0)

    def test_owner_validity(self) -> None:
        self.assertTrue(is_valid_owner("@a-b"))
        self.assertTrue(is_valid_owner("@org/team"))
        self.assertTrue(is_valid_owner("a@b.co"))
        self.assertFalse(is_valid_owner("@-a"))
        self.assertFalse(is_valid_owner("a"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


if __name__ == "__main__":
    unittest.main()
