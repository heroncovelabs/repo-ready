import unittest

from repo_ready.changelog_builder_m23_b02 import (
    build_changelog,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit_with_bang(self) -> None:
        commit = parse_commit("Feat(api)!: drop v1 routes")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "drop v1 routes")
        self.assertTrue(commit.breaking)

    def test_body_and_breaking_footer(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(
                    "fix: tidy config\r\n\r\nLonger body.\r\n\r\n"
                    f"{token}: old keys removed\r\nsee the guide\r\n"
                    "Refs #12\r\nReviewed-by: Sam"
                )
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.body, "Longer body.")
                self.assertEqual(
                    commit.footers,
                    (
                        (token, "old keys removed\nsee the guide"),
                        ("Refs", "#12"),
                        ("Reviewed-by", "Sam"),
                    ),
                )

    def test_breaking_text_that_is_not_a_footer(self) -> None:
        for message in (
            "fix: a\n\nThis is not a BREAKING CHANGE: really",
            "fix: a\n\nbreaking change: lower case",
            "fix: a\n\nbody line\nBREAKING CHANGE: no blank line before",
        ):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).breaking)

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "update readme"):
            with self.subTest(header=header):
                commit = parse_commit(header)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertEqual(commit.subject, header)
                self.assertFalse(commit.breaking)

    def test_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit(" \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_bumps(self) -> None:
        cases = (
            ("1.2.3", ["fix: a"], "1.2.4"),
            ("1.2.3", ["fix: a", "feat: b"], "1.3.0"),
            ("1.2.3", ["feat: b", "chore!: c"], "2.0.0"),
            ("v1.2.3+build.1", ["wip"], "1.2.4"),
            ("1.2.3", ["Rewrite\n\nBREAKING CHANGE: all of it"], "2.0.0"),
            ("v1.2.3", [], "1.2.3"),
            ("1.2.3", ["", "  "], "1.2.3"),
        )
        for base, commits, expected in cases:
            with self.subTest(base=base, commits=commits):
                self.assertEqual(next_version(base, commits), expected)

    def test_zero_major(self) -> None:
        cases = (
            ("0.4.2", ["fix: a"], "0.4.3"),
            ("0.4.2", ["feat: a"], "0.5.0"),
            ("0.4.2", ["feat!: a"], "0.5.0"),
            ("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"], "0.5.0"),
            ("0.0.0", ["fix: a"], "0.0.1"),
        )
        for base, commits, expected in cases:
            with self.subTest(base=base, commits=commits):
                self.assertEqual(next_version(base, commits), expected)

    def test_prerelease_base(self) -> None:
        cases = (
            ("2.0.0-rc.1", ["feat!: a"], "2.0.0"),
            ("1.3.0-rc.1", ["feat: a"], "1.3.0"),
            ("1.2.4-rc.1", ["fix: a"], "1.2.4"),
            ("1.2.4-rc.1", ["feat: a"], "1.3.0"),
            ("1.2.4-rc.1", [], "1.2.4-rc.1"),
        )
        for base, commits, expected in cases:
            with self.subTest(base=base, commits=commits):
                self.assertEqual(next_version(base, commits), expected)

    def test_invalid_input(self) -> None:
        for base in ("1.2", "01.0.0", "latest", None):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")


class TestReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump tools",
        "fix(cli): exit code",
        "Update README",
        "feat: add export",
        "perf: faster scan",
        "refactor(core)!: rename entry point\n\nBREAKING CHANGE: use run()\nnot main()",
    ]

    def test_grouped_markdown(self) -> None:
        release = build_changelog("1.4.0", self.COMMITS, "2026-01-02")
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(release.bump, "major")
        self.assertEqual(len(release.commits), 6)
        self.assertEqual(
            release.markdown,
            "## [2.0.0] - 2026-01-02\n\n"
            "### Breaking Changes\n\n"
            "- **core:** rename entry point\n"
            "  - use run() not main()\n\n"
            "### Features\n\n"
            "- add export\n\n"
            "### Fixes\n\n"
            "- faster scan\n"
            "- **cli:** exit code\n\n"
            "### Other Changes\n\n"
            "- Update README\n"
            "- bump tools\n",
        )

    def test_order_independent(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", reversed(self.COMMITS)),
        )

    def test_empty_release(self) -> None:
        release = build_changelog("0.1.0", [])
        self.assertEqual(release.bump, "none")
        self.assertEqual(release.markdown, "## [0.1.0]\n\n_No notable changes._\n")

    def test_invalid_date(self) -> None:
        for date in ("2026-02-30", "20260101", "today"):
            with self.subTest(date=date), self.assertRaises(ValueError):
                render_release_notes("1.0.0", [], date)


if __name__ == "__main__":
    unittest.main()
