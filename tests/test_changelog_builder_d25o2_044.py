import unittest

from repo_ready.changelog_builder_d25o2_044 import (
    next_version,
    parse_commit,
    render_release_notes,
)


class TestChangelogBuilder(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual((c.type, c.scope, c.subject), ("feat", "api", "add endpoint"))
        self.assertFalse(c.breaking)

    def test_bang_and_footer(self) -> None:
        self.assertTrue(parse_commit("fix!: drop x").breaking)
        c = parse_commit("fix: y\n\nBREAKING CHANGE: gone")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("gone",))

    def test_non_conventional(self) -> None:
        c = parse_commit("random words")
        self.assertFalse(c.conventional)
        self.assertEqual(next_version("1.2.3", ["random words"]), "1.2.4")

    def test_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.1", []), "0.4.1")
        with self.assertRaises(ValueError):
            next_version("1.2", [])

    def test_render(self) -> None:
        out = render_release_notes(
            "1.0.0", ["chore: z", "fix: b", "feat(x): a", "feat!: big"]
        )
        self.assertEqual(out, render_release_notes("1.0.0", ["chore: z", "fix: b", "feat(x): a", "feat!: big"]))
        pos = [out.index(h) for h in ("Breaking", "Features", "Bug Fixes", "Other")]
        self.assertEqual(pos, sorted(pos))
        self.assertIn("- **x:** a", out)


if __name__ == "__main__":
    unittest.main()
