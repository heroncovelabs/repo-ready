import unittest

from repo_ready.changelog_builder_d25o1_100 import (
    ParsedCommit,
    build_release,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParse(unittest.TestCase):
    def test_scoped_commit_with_bang(self) -> None:
        self.assertEqual(
            parse_commit("FEAT( api )!: drop v1"),
            ParsedCommit("feat", "drop v1", "api", breaking=True),
        )

    def test_plain_and_blank_scope(self) -> None:
        self.assertEqual(parse_commit("fix: a"), ParsedCommit("fix", "a"))
        self.assertEqual(parse_commit("fix(): a"), ParsedCommit("fix", "a"))

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(f"fix: a\n\nBody.\n\n{token}: config moved")
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_notes, ("config moved",))

    def test_multiline_footer_stops_at_next_footer(self) -> None:
        commit = parse_commit(
            "fix: a\r\n\r\nRefs: #1\r\nBREAKING CHANGE: first\r\n  second\r\nReviewed-by: Z"
        )
        self.assertEqual(commit.breaking_notes, ("first second",))

    def test_multiple_and_empty_footers(self) -> None:
        commit = parse_commit("fix: a\n\nBREAKING CHANGE: x\nBREAKING CHANGE: y")
        self.assertEqual(commit.breaking_notes, ("x", "y"))
        empty = parse_commit("fix: a\n\nBREAKING CHANGE:")
        self.assertEqual((empty.breaking, empty.breaking_notes), (True, ()))

    def test_text_that_is_not_a_footer(self) -> None:
        for message in (
            "fix: a\nBREAKING CHANGE: no blank line",
            "fix: a\n\nThis is not a BREAKING CHANGE: really",
            "fix: a\n\nbreaking change: lower-case",
        ):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).breaking)

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "feat:", "update docs"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(header), ParsedCommit(None, header))

    def test_non_conventional_with_breaking_footer(self) -> None:
        commit = parse_commit("Rewrite\n\nBREAKING CHANGE: all new")
        self.assertEqual(commit, ParsedCommit(None, "Rewrite", None, True, ("all new",)))

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_commits("fix: a")


class TestNextVersion(unittest.TestCase):
    def test_bumps(self) -> None:
        cases = [
            ("1.2.3", ["feat!: a"], "2.0.0"),
            ("1.2.3", ["fix: a", "feat: b"], "1.3.0"),
            ("1.2.3", ["fix: a"], "1.2.4"),
            ("1.2.3", ["whatever"], "1.2.4"),
            ("1.2.3", [], "1.2.3"),
            ("0.4.2", ["feat!: a"], "0.5.0"),
            ("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"], "0.5.0"),
            ("0.4.2", ["feat: a"], "0.5.0"),
            ("0.4.2", ["fix: a"], "0.4.3"),
            ("0.0.1", ["feat!: a"], "0.1.0"),
            ("v1.0.0+b.2", ["fix: a"], "1.0.1"),
        ]
        for base, messages, expected in cases:
            with self.subTest(base=base, messages=messages):
                self.assertEqual(next_version(base, parse_commits(messages)), expected)

    def test_prerelease_bases(self) -> None:
        cases = [
            ("v1.0.0-rc.1+b.2", ["fix: a"], "1.0.0"),
            ("2.0.0-rc.1", ["feat!: x"], "2.0.0"),
            ("1.3.0-rc.1", ["feat: a"], "1.3.0"),
            ("1.3.0-rc.1", ["feat!: a"], "2.0.0"),
            ("1.2.4-rc.1", ["fix: a"], "1.2.4"),
            ("1.2.4-rc.1", ["feat: a"], "1.3.0"),
            ("1.2.4-rc.1", ["feat!: a"], "2.0.0"),
            ("0.5.0-rc.1", ["feat!: a"], "0.5.0"),
            ("0.5.1-rc.1", ["feat!: a"], "0.6.0"),
            ("1.0.0-rc.1", [], "1.0.0"),
        ]
        for base, messages, expected in cases:
            with self.subTest(base=base, messages=messages):
                self.assertEqual(next_version(base, parse_commits(messages)), expected)

    def test_errors(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3\n", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"])  # type: ignore[list-item]


class TestRenderAndBuild(unittest.TestCase):
    def test_groups_in_order(self) -> None:
        messages = [
            "docs: readme",
            "fix(cli): crash",
            "feat: search",
            "Tidy up",
            "refactor(api)!: new client\n\nBREAKING CHANGE: old client removed",
        ]
        release = build_release("1.0.0", messages)
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(
            release.notes,
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** new client\n"
            "  - old client removed\n"
            "\n"
            "### Features\n"
            "\n"
            "- search\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **cli:** crash\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- readme\n"
            "- Tidy up\n",
        )
        self.assertEqual(release, build_release("1.0.0", iter(messages)))

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes(" ", [])
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["fix: a"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
