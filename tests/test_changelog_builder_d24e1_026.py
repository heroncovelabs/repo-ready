import unittest

from repo_ready.changelog_builder_d24e1_026 import (
    ParsedCommit,
    build_changelog,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        self.assertEqual(
            parse_commit("FEAT(cli): add --json flag"),
            ParsedCommit("feat", "add --json flag", "cli"),
        )

    def test_bang_marks_breaking(self) -> None:
        self.assertEqual(
            parse_commit("refactor(api)!: drop endpoint"),
            ParsedCommit("refactor", "drop endpoint", "api", breaking=True),
        )

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(f"fix: a\n\nBody.\n\n{token}: config moved")
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_notes, ("config moved",))

    def test_multiline_and_multiple_footers(self) -> None:
        commit = parse_commit(
            "feat: a\r\n\r\nRefs #12\r\nBREAKING CHANGE: first\r\n  continued\r\n"
            "Reviewed-by: Z\r\nBREAKING CHANGE: second"
        )
        self.assertEqual(commit.breaking_notes, ("first continued", "second"))

    def test_text_that_is_not_a_footer(self) -> None:
        for message in (
            "fix: a\n\nThis mentions BREAKING CHANGE: no",
            "fix: a\n\nSome body\nBREAKING CHANGE: still body",
            "fix: a\n\nbreaking change: lower case",
        ):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).breaking)

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "feat:", "fix(a(b)): x"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(header), ParsedCommit(None, header))

    def test_non_conventional_with_breaking_footer(self) -> None:
        commit = parse_commit("Rework storage\n\nBREAKING CHANGE: new format")
        self.assertIsNone(commit.type)
        self.assertTrue(commit.breaking)

    def test_blank_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("fix( ): a").scope)

    def test_invalid_input(self) -> None:
        for blank in ("", "  \n "):
            with self.subTest(blank=blank), self.assertRaises(ValueError):
                parse_commit(blank)
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_bumps(self) -> None:
        cases = [
            ("1.4.2", ["fix!: a", "feat: b"], "2.0.0"),
            ("1.4.2", ["fix: a", "feat: b"], "1.5.0"),
            ("1.4.2", ["fix: a"], "1.4.3"),
            ("1.4.2", ["not conventional"], "1.4.3"),
            ("1.4.2", [], "1.4.2"),
            ("0.4.2", ["feat!: a"], "0.5.0"),
            ("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"], "0.5.0"),
            ("0.4.2", ["feat: a"], "0.5.0"),
            ("0.4.2", ["fix: a"], "0.4.3"),
            ("0.0.1", ["fix!: a"], "0.1.0"),
            (" v1.0.0-rc.1+build.5 ", ["feat: a"], "1.1.0"),
        ]
        for base, messages, expected in cases:
            with self.subTest(base=base, messages=messages):
                commits = [parse_commit(message) for message in messages]
                self.assertEqual(next_version(base, commits), expected)

    def test_invalid_version(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3-", "1.2.3-01", "1.2.3.4", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]

    def test_non_commit(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["feat: a"])  # type: ignore[list-item]


class TestRenderAndBuild(unittest.TestCase):
    def test_grouped_in_order(self) -> None:
        release = build_changelog(
            "1.2.3",
            [
                "docs: readme",
                "fix(scan): crash",
                "Merge branch 'x'",
                "feat: workspaces",
                "feat(api)!: new auth\n\nBREAKING CHANGE: tokens expire",
            ],
        )
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(release.bump, "major")
        self.assertEqual(
            release.notes,
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n- **api:** new auth\n  - tokens expire\n\n"
            "### Features\n\n- workspaces\n\n"
            "### Fixes\n\n- **scan:** crash\n\n"
            "### Other Changes\n\n- readme\n- Merge branch 'x'\n",
        )

    def test_pre_1_0_breaking_reports_minor_bump(self) -> None:
        release = build_changelog("0.3.0", ["feat!: a"])
        self.assertEqual((release.version, release.bump), ("0.4.0", "minor"))

    def test_no_commits(self) -> None:
        release = build_changelog("1.0.0", [])
        self.assertEqual((release.version, release.bump), ("1.0.0", "none"))
        self.assertEqual(release.notes, "## 1.0.0\n\n_No changes._\n")

    def test_deterministic_with_generator(self) -> None:
        messages = ["feat: a", "fix: b"]
        self.assertEqual(
            build_changelog("1.0.0", iter(messages)), build_changelog("1.0.0", messages)
        )

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            build_changelog("1.0.0", "feat: a")
        with self.assertRaises(ValueError):
            build_changelog("nope", [])
        with self.assertRaises(ValueError):
            render_release_notes(" ", [])
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["feat: a"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
