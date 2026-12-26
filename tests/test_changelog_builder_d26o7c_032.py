import unittest

from repo_ready.changelog_builder_d26o7c_032 import (
    next_version,
    parse_commit,
    render_release_notes,
)


class TestChangelogBuilder(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add x")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add x", False))

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop y").breaking)

    def test_breaking_footer(self) -> None:
        c = parse_commit("feat: a\n\nBREAKING CHANGE: removed b")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("removed b",))

    def test_non_conventional(self) -> None:
        c = parse_commit("random words")
        self.assertIsNone(c.type)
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
        self.assertEqual(next_version("0.4.1", ["x: a\n\nBREAKING-CHANGE: z"]), "0.5.0")

    def test_invalid_base(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])

    def test_render(self) -> None:
        out = render_release_notes(
            "1.0.0",
            ["chore: c", "fix(s): f", "feat: g", "feat: h\n\nBREAKING CHANGE: gone", "misc"],
        )
        order = [out.index(t) for t in ("Breaking Changes", "Features", "Fixes", "Other Changes")]
        self.assertEqual(order, sorted(order))
        self.assertIn("- gone", out)
        self.assertIn("- **s:** f", out)
        self.assertEqual(out, render_release_notes("1.0.0", ["misc", "feat: h\n\nBREAKING CHANGE: gone", "feat: g", "fix(s): f", "chore: c"]))


if __name__ == "__main__":
    unittest.main()
