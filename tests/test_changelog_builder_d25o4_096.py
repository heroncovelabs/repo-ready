import unittest

from repo_ready.changelog_builder_d25o4_096 import (
    build_release,
    next_version,
    parse_commit,
    render_changelog,
)


class TestParse(unittest.TestCase):
    def test_scoped(self):
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual(
            (c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add endpoint", False)
        )

    def test_bang(self):
        self.assertTrue(parse_commit("fix!: drop old").breaking)

    def test_footer(self):
        c = parse_commit("feat: x\n\nBREAKING CHANGE: gone\nmore")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "gone more")

    def test_non_conventional(self):
        c = parse_commit("random words")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "random words")


class TestVersion(unittest.TestCase):
    def test_stable(self):
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")

    def test_zero_x(self):
        self.assertEqual(next_version("0.4.0", ["feat: b"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["fix: b\n\nBREAKING CHANGE: x"]), "0.5.0")

    def test_none(self):
        self.assertEqual(next_version("1.0.0", ["chore: x", "hello"]), "1.0.0")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            next_version("abc", [])


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self):
        msgs = ["fix: z", "docs: d", "feat(b): f2", "feat(a): f1", "oops", "chore!: kill"]
        out = render_changelog("2.0.0", msgs)
        idx = [out.index(h) for h in ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")]
        self.assertEqual(idx, sorted(idx))
        self.assertLess(out.index("f1"), out.index("f2"))
        self.assertEqual(out, render_changelog("2.0.0", list(reversed(msgs))))

    def test_build_release(self):
        v, md = build_release("1.0.0", ["feat: a"], "2024-01-01")
        self.assertEqual(v, "1.1.0")
        self.assertTrue(md.startswith("## 1.1.0 (2024-01-01)"))


if __name__ == "__main__":
    unittest.main()
