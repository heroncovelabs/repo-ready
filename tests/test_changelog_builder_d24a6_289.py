import unittest

from repo_ready.changelog_builder_d24a6_289 import (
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
        self.assertTrue(parse_commit("fix!: drop thing").breaking)

    def test_footer(self) -> None:
        c = parse_commit("feat: x\n\nbody\n\nBREAKING CHANGE: old api gone")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("old api gone",))

    def test_non_conventional(self) -> None:
        c = parse_commit("Update readme")
        self.assertEqual((c.type, c.conventional, c.breaking), ("other", False, False))


class TestVersion(unittest.TestCase):
    def test_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["chore: b", "nonsense"]), "1.2.3")

    def test_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: a\n\nBREAKING CHANGE: x"]), "0.5.0")

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self) -> None:
        msgs = ["chore: tidy", "fix(core): bug", "feat: new", "feat(x)!: gone", "random"]
        a = render_changelog("2.0.0", msgs)
        b = render_changelog("2.0.0", list(reversed(msgs)))
        self.assertEqual(a, b)
        heads = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")
        idx = [a.index(h) for h in heads]
        self.assertEqual(idx, sorted(idx))
        self.assertIn("- **core:** bug", a)

    def test_build_release(self) -> None:
        v, notes = build_release("0.1.0", ["feat: a"], "2024-01-01")
        self.assertEqual(v, "0.1.1")
        self.assertTrue(notes.startswith("## 0.1.1 (2024-01-01)"))


if __name__ == "__main__":
    unittest.main()
