import unittest

from repo_ready.changelog_builder_d24e1_350 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        self.assertEqual(parse_commit("FEAT(cli): add flag"), Commit("feat", "add flag", "cli"))

    def test_bang_and_blank_scope(self) -> None:
        self.assertEqual(parse_commit("fix()!: drop it"), Commit("fix", "drop it", breaking=True))

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(f"feat: x\n\nBody.\n\n{token}: config moved")
                self.assertEqual(
                    commit,
                    Commit("feat", "x", breaking=True, breaking_description="config moved"),
                )

    def test_footer_continuation_and_following_footers(self) -> None:
        message = (
            "fix: x\r\n\r\nRefs #12\r\nBREAKING CHANGE: first\r\n  second\r\n\r\n"
            "third\r\nReviewed-by: A\r\nBREAKING-CHANGE: other"
        )
        self.assertEqual(parse_commit(message).breaking_description, "first second third; other")

    def test_body_text_is_not_a_footer(self) -> None:
        for message in (
            "feat: x\n\nSome prose\nBREAKING CHANGE: not a footer",
            "feat: x\nBREAKING CHANGE: no blank line",
            "feat: x\n\nbreaking change: lower case",
        ):
            with self.subTest(message=message):
                self.assertEqual(parse_commit(message), Commit("feat", "x"))

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "feat:", "update stuff"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(header), Commit(None, header))

    def test_non_conventional_with_breaking_footer(self) -> None:
        commit = parse_commit("Rework\n\nBREAKING CHANGE: api gone")
        self.assertEqual(
            commit, Commit(None, "Rework", breaking=True, breaking_description="api gone")
        )

    def test_invalid_messages(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_bumps(self) -> None:
        cases = [
            ("1.2.3", ["fix: a", "feat!: b"], "2.0.0"),
            ("1.2.3", ["fix: a", "feat: b"], "1.3.0"),
            ("1.2.3", ["fix: a"], "1.2.4"),
            ("1.2.3", ["wip"], "1.2.4"),
            ("1.2.3", [], "1.2.3"),
            ("0.2.3", ["feat!: b"], "0.3.0"),
            ("0.2.3", ["fix: a\n\nBREAKING CHANGE: b"], "0.3.0"),
            ("0.2.3", ["feat: b"], "0.3.0"),
            ("0.2.3", ["fix: a"], "0.2.4"),
            ("0.0.1", ["feat!: b"], "0.1.0"),
            ("v1.0.0-rc.1+build.5", ["fix: a"], "1.0.1"),
        ]
        for base, messages, expected in cases:
            with self.subTest(base=base, messages=messages):
                commits = [parse_commit(message) for message in messages]
                self.assertEqual(next_version(base, commits), expected)

    def test_invalid_versions(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3.4", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]

    def test_non_commit(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["feat: a"])  # type: ignore[list-item]


class TestRenderAndBuild(unittest.TestCase):
    def test_grouped_order(self) -> None:
        release = build_release(
            "1.0.0",
            [
                "docs: readme",
                "fix(core): crash",
                "Merge branch 'x'",
                "feat: search",
                "refactor(api)!: new shape",
                "feat(ui): theme\n\nBREAKING CHANGE: old themes removed",
            ],
        )
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(release.bump, "major")
        self.assertEqual(
            release.notes,
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n"
            "- **api:** new shape\n"
            "- **ui:** theme (BREAKING CHANGE: old themes removed)\n\n"
            "### Features\n\n"
            "- search\n\n"
            "### Fixes\n\n"
            "- **core:** crash\n\n"
            "### Other Changes\n\n"
            "- readme\n"
            "- Merge branch 'x'\n",
        )

    def test_pre_one_bump_level(self) -> None:
        release = build_release("0.4.1", ["feat!: x"])
        self.assertEqual((release.version, release.bump), ("0.5.0", "minor"))

    def test_no_commits(self) -> None:
        release = build_release("1.0.0", [])
        self.assertIsNone(release.bump)
        self.assertEqual(release.notes, "## 1.0.0\n\n_No notable changes._\n")

    def test_render_errors(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes(" ", [])
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["feat: a"])  # type: ignore[list-item]

    def test_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_release("1.0.0", "feat: a")


if __name__ == "__main__":
    unittest.main()
