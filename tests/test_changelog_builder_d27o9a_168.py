import unittest

from repo_ready.changelog_builder_d27o9a_168 import (
    Commit,
    build_changelog,
    next_version,
    parse_commit,
    render_changelog,
)

class TestParseCommit(unittest.TestCase):
    def test_scoped_commit_with_breaking_marker(self) -> None:
        self.assertEqual(
            parse_commit("FEAT(api/v2)!: replace the client\n\nDetails."),
            Commit(type="feat", scope="api/v2", subject="replace the client", breaking=True),
        )

    def test_unscoped_fix(self) -> None:
        self.assertEqual(
            parse_commit("fix: reject empty input"),
            Commit(type="fix", scope=None, subject="reject empty input"),
        )

    def test_breaking_footer_after_body_and_another_trailer(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                message = (
                    "refactor(parser): drop the old mode\r\n"
                    "\r\n"
                    "This removes an obsolete code path.\r\n"
                    "\r\n"
                    "Refs #42\r\n"
                    f"{token}: callers must select a new mode\r\n"
                    "  before parsing.\r\n"
                    "Reviewed-by: A Reviewer\r\n"
                )
                self.assertEqual(
                    parse_commit(message),
                    Commit(
                        type="refactor",
                        scope="parser",
                        subject="drop the old mode",
                        breaking=True,
                    ),
                )

    def test_breaking_footer_can_have_a_continued_description(self) -> None:
        self.assertEqual(
            parse_commit("fix: update parser\n\nBREAKING CHANGE: \n  Use strict mode."),
            Commit(type="fix", scope=None, subject="update parser", breaking=True),
        )

    def test_breaking_phrase_in_subject_or_body_is_not_a_footer(self) -> None:
        message = (
            "docs: explain BREAKING CHANGE markers\n"
            "\n"
            "The following is an example in the body:\n"
            "BREAKING CHANGE: remove an example\n"
            "\n"
            "Refs: #42"
        )
        self.assertEqual(
            parse_commit(message),
            Commit(type="docs", scope=None, subject="explain BREAKING CHANGE markers"),
        )

    def test_non_conventional_and_partial_headers(self) -> None:
        for message in (
            "",
            "Merge branch 'main'",
            "Update documentation\n\nBREAKING CHANGE: not a conventional commit",
            "feat(): empty scope",
            "fix:   ",
            "fix:no separating space",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))

class TestNextVersion(unittest.TestCase):
    def test_highest_bump_wins_and_resets_lower_components(self) -> None:
        self.assertEqual(next_version("2.4.8", ["fix: retry"]), "2.4.9")
        self.assertEqual(
            next_version("2.4.8", ["feat: add retries", "fix: log errors"]),
            "2.5.0",
        )
        self.assertEqual(
            next_version(
                "2.4.8",
                ["fix!: drop legacy input", "feat: add retries", "fix: log errors"],
            ),
            "3.0.0",
        )

    def test_pre_one_zero_bumps(self) -> None:
        cases = (
            ("0.0.9", "fix: retry", "0.0.10"),
            ("0.4.8", "fix: retry", "0.4.9"),
            ("0.4.8", "feat: add retries", "0.5.0"),
            ("0.4.8", "refactor!: drop old mode", "0.5.0"),
            ("0.9.9", "fix: replace input\n\nBREAKING CHANGE: new input", "0.10.0"),
        )
        for base, message, expected in cases:
            with self.subTest(base=base, message=message):
                self.assertEqual(next_version(base, [message]), expected)

    def test_empty_or_other_commits_leave_version_unchanged(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertEqual(
            next_version("1.2.3", ["docs: update help", "Merge branch 'main'"]),
            "1.2.3",
        )

    def test_prerelease_and_build_metadata(self) -> None:
        base = "1.2.3-rc.1+build.007"
        self.assertEqual(next_version(base, ["chore: tidy files"]), base)
        self.assertEqual(next_version(base, ["fix: retry"]), "1.2.4")

    def test_invalid_semver_is_rejected_even_without_changes(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-01", "1.2.3+", "1.2.3-rc..1"):
            with self.subTest(version=version):
                with self.assertRaisesRegex(ValueError, "Invalid SemVer"):
                    next_version(version, [])

class TestChangelog(unittest.TestCase):
    def test_grouping_priority_stable_order_and_plain_subjects(self) -> None:
        messages = [
            "Reorganize files\n\nIgnore this body.",
            "fix: retry requests",
            "feat(cli): add help",
            "fix(api): drop v1\n\nBREAKING CHANGE: use v2",
            "docs: explain configuration",
            "feat: add diagnostics",
        ]
        result = build_changelog("1.9.2", iter(messages))
        self.assertEqual(result.version, "2.0.0")
        self.assertEqual(
            result.markdown,
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop v1\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add help\n"
            "- add diagnostics\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- retry requests\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Reorganize files\n"
            "- explain configuration\n",
        )
        self.assertEqual(build_changelog("1.9.2", messages), result)

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(render_changelog("1.2.3", ["", " \n "]), "## 1.2.3\n")

    def test_parsed_commits_and_markdown_punctuation(self) -> None:
        result = build_changelog(
            "1.2.3", [Commit("fix", "file_io", "handle [paths] & <names>")]
        )
        self.assertEqual(
            result.markdown,
            "## 1.2.4\n\n### Fixes\n\n"
            "- **file\\_io:** handle \\[paths\\] &amp; &lt;names&gt;\n",
        )
