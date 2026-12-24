import unittest

from repo_ready.changelog_builder_m23_a02 import (
    next_version,
    parse_commit,
    parse_version,
    render_changelog,
)


class TestChangelogBuilder(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add thing")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add thing", False))

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop x").breaking)

    def test_breaking_footer(self) -> None:
        c = parse_commit("feat: x\n\nbody\n\nBREAKING CHANGE: removed y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "removed y")

    def test_non_conventional(self) -> None:
        c = parse_commit("Update stuff")
        self.assertFalse(c.conventional)
        self.assertEqual(c.type, "other")
        self.assertFalse(c.breaking)

    def test_bumps_post_1(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(next_version("v1.2.3", ["chore: b"]), "1.2.3")

    def test_bumps_pre_1(self) -> None:
        self.assertEqual(next_version("0.4.0", ["feat: a"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["fix: a"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["fix: a\n\nBREAKING CHANGE: z"]), "0.5.0")

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2")

    def test_render_order_and_determinism(self) -> None:
        commits = ["fix: z", "docs: d", "feat(ui): f", "feat!: big", "feat(ui): f"]
        out = render_changelog("1.0.0", commits)
        self.assertEqual(out, render_changelog("1.0.0", list(reversed(commits))))
        idx = [out.index(h) for h in ("Breaking Changes", "Features", "Fixes", "Other Changes")]
        self.assertEqual(idx, sorted(idx))
        self.assertIn("- **ui:** f", out)


if __name__ == "__main__":
    unittest.main()
