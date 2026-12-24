import unittest

from repo_ready.changelog_builder_d24a6_138 import (
    build_release,
    next_version,
    parse_commit,
    render_changelog,
)


class TestParse(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add endpoint", False))

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop old").breaking)

    def test_footer(self) -> None:
        c = parse_commit("feat: x\n\nbody\n\nBREAKING CHANGE: removed y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("removed y",))

    def test_non_conventional(self) -> None:
        c = parse_commit("Update readme")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)


class TestVersion(unittest.TestCase):
    def test_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["chore: b", "oops"]), "1.2.3")

    def test_zero_x(self) -> None:
        self.assertEqual(next_version("0.4.0", ["feat: a"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["fix: a"]), "0.4.1")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: z"]), "0.5.0")

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self) -> None:
        commits = ["chore: tidy", "fix(core): bug", "feat: new", "feat(ui)!: redo", "random message"]
        a = render_changelog("2.0.0", commits, "2026-01-01")
        b = render_changelog("2.0.0", list(reversed(commits)), "2026-01-01")
        self.assertEqual(a, b)
        pos = [a.index(h) for h in ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")]
        self.assertEqual(pos, sorted(pos))
        self.assertIn("- **core:** bug", a)
        self.assertIn("## 2.0.0 - 2026-01-01", a)

    def test_build_release(self) -> None:
        v, notes = build_release("0.1.0", ["feat: a"])
        self.assertEqual(v, "0.1.1")
        self.assertIn("## 0.1.1", notes)


if __name__ == "__main__":
    unittest.main()
