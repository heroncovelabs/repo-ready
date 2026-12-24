import unittest

from repo_ready.changelog_builder_m23_d02 import (
    next_version,
    parse_commit,
    render_release_notes,
)


class TestChangelogBuilder(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add thing")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add thing", False))

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop it").breaking)

    def test_breaking_footer(self) -> None:
        c = parse_commit("feat: x\n\nbody\n\nBREAKING CHANGE: api removed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "api removed")

    def test_non_conventional(self) -> None:
        c = parse_commit("random words")
        self.assertFalse(c.conventional)
        self.assertEqual(next_version("1.2.3", ["random words"]), "1.2.3")

    def test_bumps_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["fix: a", "feat!: b"]), "2.0.0")

    def test_bumps_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.0", ["feat: b"]), "0.4.1")
        self.assertEqual(next_version("0.4.2", ["fix: b"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: b\n\nBREAKING CHANGE: z"]), "0.5.0")

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])

    def test_render_order(self) -> None:
        out = render_release_notes(
            "1.0.0",
            ["chore: tidy", "fix(a): f", "feat: g", "feat!: h", "wip"],
        )
        order = [out.index(t) for t in ("Breaking Changes", "Features", "Fixes", "Other Changes")]
        self.assertEqual(order, sorted(order))
        self.assertIn("- **a:** f", out)
        self.assertEqual(out, render_release_notes("1.0.0", ["wip", "feat!: h", "feat: g", "fix(a): f", "chore: tidy"]))


if __name__ == "__main__":
    unittest.main()
