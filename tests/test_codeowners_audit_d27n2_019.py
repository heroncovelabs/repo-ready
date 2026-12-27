import unittest

from repo_ready.codeowners_audit_d27n2_019 import (
    CodeownersError,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestCodeownersAudit(unittest.TestCase):
    def test_parse_comments(self) -> None:
        rules = parse_codeowners("# c\n\n*.py @a # trailing\n/docs/ @b @org/t\n")
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules],
                         [(3, "*.py", ("@a",)), (4, "/docs/", ("@b", "@org/t"))])

    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @a\nsrc/ @b\nsrc/x.py @c\n")
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@c",))
        self.assertEqual(resolve_owners(rules, "src/y.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "z.txt"), ("@a",))

    def test_anchored_vs_unanchored(self) -> None:
        rules = parse_codeowners("/build.py @a\nutil.py @b\ndocs/*.md @c\n")
        self.assertEqual(resolve_owners(rules, "build.py"), ("@a",))
        self.assertEqual(resolve_owners(rules, "x/build.py"), ())
        self.assertEqual(resolve_owners(rules, "x/y/util.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@c",))
        self.assertEqual(resolve_owners(rules, "a/docs/a.md"), ())
        self.assertEqual(resolve_owners(rules, "docs/sub/a.md"), ())

    def test_globs_and_dirs(self) -> None:
        rules = parse_codeowners("docs/* @a\napps/**/test.py @b\nlib/ @c\n")
        self.assertEqual(resolve_owners(rules, "docs/x/y"), ())
        self.assertEqual(resolve_owners(rules, "apps/test.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "apps/a/b/test.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "lib/a/b"), ("@c",))
        self.assertEqual(resolve_owners(rules, "lib"), ())

    def test_unowned_and_coverage(self) -> None:
        rep = audit_codeowners("src/ @a\ndocs/ @b @a\n", ["src/x", "docs/y", "README", "other/z"])
        self.assertEqual(rep.unowned_files, ("README", "other/z"))
        self.assertEqual(rep.coverage_percent, 50.0)
        self.assertEqual(rep.owner_counts, (("@a", 2), ("@b", 1)))

    def test_empty_files(self) -> None:
        self.assertEqual(audit_codeowners("* @a", []).coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        rep = audit_codeowners("src/a.py @a\nsrc/ @b\nnothing/ @c\n", ["src/a.py", "src/b.py"])
        self.assertEqual([(d.line, d.reason) for d in rep.dead_rules], [(1, "shadowed"), (3, "no-match")])

    def test_invalid_owners(self) -> None:
        rep = audit_codeowners("* @a\nsrc/ nobody @-bad\n", ["src/x"])
        self.assertEqual(rep.invalid_owners, ((2, "nobody"), (2, "@-bad")))
        self.assertEqual(rep.owner_counts, (("@a", 1),))
        self.assertTrue(is_valid_owner("a@b.com"))
        self.assertTrue(is_valid_owner("@org/team-1"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))

    def test_ownerless_rule_unowns(self) -> None:
        rep = audit_codeowners("* @a\nvendor/\n", ["vendor/x", "a"])
        self.assertEqual(rep.unowned_files, ("vendor/x",))

    def test_errors(self) -> None:
        with self.assertRaises(CodeownersError):
            audit_codeowners("* @a", ["  "])
        with self.assertRaises(CodeownersError):
            audit_codeowners("* @a", "abc")
        with self.assertRaises(CodeownersError):
            parse_codeowners(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
