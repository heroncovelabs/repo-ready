import unittest

from repo_ready.changelog_builder_d24e1_050 import (
    build_release,
    next_version,
    parse_commit,
    render_changelog,
)


class TestParse(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual(
            (c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add endpoint", False)
        )

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop old").breaking)

    def test_footer(self) -> None:
        c = parse_commit("feat: x\n\nbody\n\nBREAKING CHANGE: config renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "config renamed")

    def test_non_conventional(self) -> None:
        c = parse_commit("Update readme")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertEqual(c.subject, "Update readme")


class TestVersion(unittest.TestCase):
    def test_post_1_0(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")

    def test_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.0", ["feat: b"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["feat: b\n\nBREAKING CHANGE: x"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["chore: b"]), "0.4.3")

    def test_no_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", ["fix: a"])


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self) -> None:
        commits = ["chore: tidy", "fix(core): bug", "feat: new", "feat!: gone", "random"]
        out = render_changelog("2.0.0", commits, "2024-01-01")
        self.assertEqual(out, render_changelog("2.0.0", list(commits), "2024-01-01"))
        heads = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")
        idx = [out.index(h) for h in heads]
        self.assertEqual(idx, sorted(idx))
        self.assertIn("- **core:** bug", out)
        self.assertTrue(out.startswith("## 2.0.0 (2024-01-01)"))

    def test_build_release(self) -> None:
        v, md = build_release("0.1.0", ["feat: a"])
        self.assertEqual(v, "0.1.1")
        self.assertIn("## 0.1.1", md)


if __name__ == "__main__":
    unittest.main()
