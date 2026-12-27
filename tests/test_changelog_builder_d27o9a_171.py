import unittest

from repo_ready.changelog_builder_d27o9a_171 import (
    next_version,
    parse_commit,
    render_changelog,
)


class TestChangelogBuilder(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add x")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add x", False))

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop y").breaking)

    def test_footer(self) -> None:
        c = parse_commit("feat: a\n\nBREAKING CHANGE: removed b")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "removed b")

    def test_non_conventional(self) -> None:
        c = parse_commit("random words")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)
        self.assertEqual(next_version("1.2.3", ["random words"]), "1.2.3")

    def test_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")

    def test_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat!: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.1", ["feat: b"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: b"]), "0.4.2")

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])

    def test_render_order_and_determinism(self) -> None:
        msgs = ["chore: z", "fix: f", "feat(a): g", "feat: h\n\nBREAKING CHANGE: big"]
        out = render_changelog("1.0.0", msgs)
        self.assertEqual(out, render_changelog("1.0.0", list(reversed(msgs))))
        idx = [out.index(t) for t in ("Breaking Changes", "Features", "Fixes", "Other Changes")]
        self.assertEqual(idx, sorted(idx))
        self.assertIn("- **a:** g", out)
        self.assertIn("- big", out)


if __name__ == "__main__":
    unittest.main()
