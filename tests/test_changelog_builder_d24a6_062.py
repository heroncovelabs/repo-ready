import unittest

from repo_ready.changelog_builder_d24a6_062 import (
    next_version,
    parse_commit,
    render_changelog,
)


class TestParse(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add endpoint", False))

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop old flag").breaking)

    def test_breaking_footer(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING CHANGE: removed y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "removed y")

    def test_non_conventional(self) -> None:
        c = parse_commit("Update readme")
        self.assertIsNone(c.type)
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)


class TestVersion(unittest.TestCase):
    def test_post_1_0(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")

    def test_pre_1_0(self) -> None:
        self.assertEqual(next_version("0.4.0", ["feat!: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.0", ["feat: b"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["fix: b"]), "0.4.1")

    def test_no_release(self) -> None:
        self.assertEqual(next_version("1.0.0", ["docs: a", "random"]), "1.0.0")

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", [])


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self) -> None:
        msgs = ["fix: z", "feat(a): y", "chore: c", "feat: x\n\nBREAKING CHANGE: gone", "odd"]
        out = render_changelog("2.0.0", msgs)
        self.assertEqual(out, render_changelog("2.0.0", list(reversed(msgs))))
        idx = [out.index(h) for h in ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")]
        self.assertEqual(idx, sorted(idx))
        self.assertIn("- **a:** y", out)


if __name__ == "__main__":
    unittest.main()
