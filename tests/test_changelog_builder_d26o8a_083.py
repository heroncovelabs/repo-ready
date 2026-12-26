import unittest

from repo_ready.changelog_builder_d26o8a_083 import (
    next_version,
    parse_commit,
    parse_version,
    render_changelog,
)


class TestBuilder(unittest.TestCase):
    def test_scoped(self):
        c = parse_commit("feat(api): add x")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add x", False))

    def test_bang(self):
        self.assertTrue(parse_commit("fix!: drop y").breaking)

    def test_footer(self):
        c = parse_commit("feat: a\n\nBREAKING CHANGE: gone")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "gone")

    def test_non_conventional(self):
        c = parse_commit("random words")
        self.assertFalse(c.conventional)
        self.assertEqual(c.type, "other")

    def test_bumps_stable(self):
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")

    def test_bumps_zero_x(self):
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: x"]), "0.5.0")

    def test_invalid_version(self):
        with self.assertRaises(ValueError):
            parse_version("1.2")

    def test_render_order_and_determinism(self):
        msgs = ["chore: z", "fix: b", "feat(s): a", "feat!: big", "oops"]
        out = render_changelog("1.0.0", msgs)
        self.assertEqual(out, render_changelog("1.0.0", list(reversed(msgs))))
        idx = [out.index(t) for t in ("Breaking Changes", "Features", "Fixes", "Other Changes")]
        self.assertEqual(idx, sorted(idx))
        self.assertIn("- **s:** a", out)


if __name__ == "__main__":
    unittest.main()
