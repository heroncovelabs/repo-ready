import unittest

from repo_ready.changelog_builder_d25o2_020 import (
    next_version,
    parse_commit,
    parse_version,
    render_changelog,
)

MSGS = ["docs: d", "fix(b): f", "feat(a): g", "feat!: h\n\nBREAKING CHANGE: big", "odd"]


class TestChangelogBuilder(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add x")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add x", False))

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop y").breaking)

    def test_breaking_footer(self) -> None:
        c = parse_commit("feat: a\n\nbody\n\nBREAKING CHANGE: old api gone\nmore\n\nRefs: #1")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "old api gone more")

    def test_non_conventional(self) -> None:
        c = parse_commit("Merge branch main")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)
        self.assertFalse(parse_commit("feat:nospace").conventional)

    def test_bumps_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["chore: x", "random"]), "1.2.3")

    def test_bumps_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat: b"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: b"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: b\n\nBREAKING CHANGE: z"]), "0.5.0")

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2")

    def test_render(self) -> None:
        out = render_changelog("1.0.0", MSGS)
        self.assertEqual(
            out,
            "## 1.0.0\n\n### Breaking Changes\n- big\n\n### Features\n- **a:** g\n\n"
            "### Fixes\n- **b:** f\n\n### Other Changes\n- d\n- odd\n",
        )
        self.assertEqual(out, render_changelog("1.0.0", list(reversed(MSGS))))


if __name__ == "__main__":
    unittest.main()
