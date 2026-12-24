import unittest

from repo_ready.codeowners_audit_d24a6_263 import (
    audit,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners(text, path):
    return resolve_owners(parse_codeowners(text), path)[0]


class TestParse(unittest.TestCase):
    def test_comments_and_blanks(self):
        rules = parse_codeowners("# c\n\n*.py @a  # trailing\n/docs/ @b @c\n")
        self.assertEqual(
            [(r.pattern, r.owners, r.line) for r in rules],
            [("*.py", ("@a",), 3), ("/docs/", ("@b", "@c"), 4)],
        )


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self):
        t = "* @a\n*.py @b\n/src/ @c\n"
        self.assertEqual(owners(t, "src/x.py"), ("@c",))
        self.assertEqual(owners(t, "x.py"), ("@b",))
        self.assertEqual(owners(t, "README"), ("@a",))

    def test_anchored_vs_unanchored(self):
        t = "/build/ @a\ndocs @b\n"
        self.assertEqual(owners(t, "build/x"), ("@a",))
        self.assertEqual(owners(t, "src/build/x"), ())
        self.assertEqual(owners(t, "src/docs/x"), ("@b",))
        self.assertEqual(owners("src/*.py @a\n", "lib/src/x.py"), ())
        self.assertEqual(owners("src/*.py @a\n", "src/x.py"), ("@a",))
        self.assertEqual(owners("src/*.py @a\n", "src/d/x.py"), ())

    def test_globs(self):
        self.assertEqual(owners("**/logs @a\n", "a/b/logs/x"), ("@a",))
        self.assertEqual(owners("a/**/z.txt @a\n", "a/z.txt"), ("@a",))
        self.assertEqual(owners("a/**/z.txt @a\n", "a/b/c/z.txt"), ("@a",))
        self.assertEqual(owners("f?.txt @a\n", "fo.txt"), ("@a",))
        self.assertEqual(owners("f?.txt @a\n", "foo.txt"), ())

    def test_dir_only_pattern(self):
        self.assertEqual(owners("docs/ @a\n", "docs"), ())
        self.assertEqual(owners("docs/ @a\n", "x/docs/y.md"), ("@a",))

    def test_ownerless_rule_unowns(self):
        self.assertEqual(owners("* @a\n/vendor/\n", "vendor/x"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_and_counts(self):
        r = audit("*.py @a\n/docs/ @b @a\n", ["x.py", "docs/i.md", "LICENSE", "y.py"])
        self.assertEqual(r.unowned_files, ("LICENSE",))
        self.assertEqual(r.owner_counts, (("@a", 3), ("@b", 1)))
        self.assertEqual(r.coverage_percent, 75.0)
        self.assertEqual((r.total_files, r.owned_files), (4, 3))

    def test_dead_rules(self):
        r = audit("*.py @a\n/nothing/ @b\n* @c\n", ["x.py", "y.txt"])
        self.assertEqual([x.line for x in r.shadowed_rules], [1])
        self.assertEqual([x.line for x in r.unmatched_rules], [2])
        self.assertEqual([x.line for x in r.dead_rules], [1, 2])

    def test_invalid_owners(self):
        r = audit("* @ok @org/team a@b.io bad -x\n", ["f"])
        self.assertEqual(r.invalid_owners, ((1, "bad"), (1, "-x")))
        self.assertTrue(is_valid_owner("@org/team"))
        self.assertFalse(is_valid_owner("@"))

    def test_deterministic_and_empty(self):
        a = audit("* @a\n", ["b", "a", "a"])
        b = audit("* @a\n", ["a", "b"])
        self.assertEqual(a, b)
        self.assertEqual(audit("* @a\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
