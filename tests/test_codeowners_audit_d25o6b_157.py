import unittest

from repo_ready.codeowners_audit_d25o6b_157 import (
    audit_text,
    is_valid_owner,
    matches,
    parse_codeowners,
    resolve_owners,
)


class TestCodeownersAudit(unittest.TestCase):
    def test_parse_skips_comments(self) -> None:
        rules = parse_codeowners("# hi\n\n*.py @a  # trailing\n/docs/ @b @o/t\n")
        self.assertEqual(len(rules), 2)
        self.assertEqual(rules[0].owners, ("@a",))
        self.assertEqual(rules[1].owners, ("@b", "@o/t"))
        self.assertEqual(rules[1].line, 4)

    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\nsrc/*.py @src\n")
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "x.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README"), ("@all",))

    def test_anchored_vs_unanchored(self) -> None:
        self.assertTrue(matches("*.md", "a/b/c.md"))
        self.assertTrue(matches("docs", "x/docs/a.txt"))
        self.assertTrue(matches("/docs/", "docs/a/b.txt"))
        self.assertFalse(matches("/docs/", "x/docs/a.txt"))
        self.assertFalse(matches("src/*.py", "a/src/x.py"))
        self.assertFalse(matches("/*.py", "a/x.py"))
        self.assertTrue(matches("a/**/z.py", "a/b/c/z.py"))
        self.assertTrue(matches("a/**/z.py", "a/z.py"))

    def test_unowned_and_coverage(self) -> None:
        rep = audit_text(
            "*.py @a\ndocs/ @b\n", ["x.py", "docs/a.md", "LICENSE", "y.py"]
        )
        self.assertEqual(rep.unowned, ["LICENSE"])
        self.assertEqual(rep.owner_counts, {"@a": 2, "@b": 1})
        self.assertEqual(rep.coverage_percent, 75.0)

    def test_empty_ownership_unsets(self) -> None:
        rep = audit_text("* @a\ndocs/\n", ["docs/x", "y"])
        self.assertEqual(rep.unowned, ["docs/x"])

    def test_dead_rules(self) -> None:
        rep = audit_text("*.py @a\n* @b\nnothing/ @c\n", ["x.py", "y.txt"])
        self.assertEqual([r.pattern for r in rep.dead_rules], ["*.py"])
        self.assertEqual([r.pattern for r in rep.unmatched_rules], ["nothing/"])

    def test_invalid_owners(self) -> None:
        self.assertTrue(is_valid_owner("@user"))
        self.assertTrue(is_valid_owner("@org/team"))
        self.assertTrue(is_valid_owner("a@b.com"))
        self.assertFalse(is_valid_owner("user"))
        self.assertFalse(is_valid_owner("@"))
        rep = audit_text("* @ok bad\n", ["x"])
        self.assertEqual(rep.invalid_owners, [(1, "bad")])

    def test_empty_file_list(self) -> None:
        rep = audit_text("* @a\n", [])
        self.assertEqual(rep.coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
