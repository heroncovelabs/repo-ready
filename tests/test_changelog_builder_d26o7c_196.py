import unittest

from repo_ready.changelog_builder_d26o7c_196 import (
    Commit,
    build_changelog,
    next_version,
    parse_commit,
    render_changelog,
)

class TestParseCommit(unittest.TestCase):
    def test_scoped_header_with_breaking_marker(self) -> None:
        self.assertEqual(
            parse_commit("Feat(api/v2)!: replace the endpoint"),
            Commit("feat", "api/v2", "replace the endpoint", breaking=True),
        )

    def test_breaking_footer_among_other_trailers(self) -> None:
        self.assertEqual(
            parse_commit(
                "refactor: replace the config reader\r\n"
                "\r\n"
                "This is the commit body.\r\n"
                "\r\n"
                "Refs #123\r\n"
                "BREAKING CHANGE: Drop the legacy file format.\r\n"
                "Use TOML instead.\r\n"
                "Reviewed-by: A Reviewer\r\n"
            ),
            Commit(
                "refactor",
                None,
                "replace the config reader",
                breaking=True,
                breaking_description="Drop the legacy file format.\nUse TOML instead.",
            ),
        )

    def test_hyphenated_breaking_footer(self) -> None:
        self.assertEqual(
            parse_commit("fix: change defaults\n\nBREAKING-CHANGE: Update your config"),
            Commit("fix", None, "change defaults", True, "Update your config"),
        )

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        expected = Commit("docs", None, "explain releases")
        for body in (
            "This example mentions BREAKING CHANGE: not a footer.",
            "For example:\nBREAKING CHANGE: an example marker",
            "BREAKING CHANGE: an example marker\n\nRefs #123",
        ):
            with self.subTest(body=body):
                self.assertEqual(parse_commit(f"docs: explain releases\n\n{body}"), expected)

    def test_non_conventional_and_empty_messages(self) -> None:
        self.assertEqual(
            parse_commit("Merge branch 'topic'\n\nMerge details."),
            Commit(None, None, "Merge branch 'topic'"),
        )
        for header in ("feat(): empty scope", "feat(  ): blank scope", "fix:"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(header), Commit(None, None, header))
        self.assertIsNone(parse_commit(" \n\t"))

class TestNextVersion(unittest.TestCase):
    def test_strongest_change_wins(self) -> None:
        commits = ["fix: handle empty input", "feat: add an option"]
        self.assertEqual(next_version("1.2.3", commits[:1]), "1.2.4")
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")
        commits.append("refactor: replace storage\n\nBREAKING CHANGE: New disk format")
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_pre_one_bumps(self) -> None:
        cases = (
            ("0.0.0", "fix: handle empty input", "0.0.1"),
            ("0.4.7", "fix: handle empty input", "0.4.8"),
            ("0.4.7", "feat(ui): add search", "0.5.0"),
            ("0.4.7", "fix(api)!: change response format", "0.5.0"),
            ("0.9.9", "feat!: remove a command", "0.10.0"),
            ("0.4.7", "chore: update tooling", "0.4.7"),
        )
        for base, message, expected in cases:
            with self.subTest(base=base, message=message):
                self.assertEqual(next_version(base, [message]), expected)

    def test_semver_suffixes(self) -> None:
        base = "1.2.3-rc.1+build.001"
        self.assertEqual(next_version(base, ["docs: update help", "Merge branch x"]), base)
        self.assertEqual(next_version(base, [Commit("perf", None, "cache lookups")]), "1.2.4")

    def test_invalid_versions(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.01", "1.2.3+", "1.2.3\n"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                next_version(version, [])

class TestChangelog(unittest.TestCase):
    def test_group_order_and_deterministic_sorting(self) -> None:
        commits = [
            "miscellaneous update",
            "fix: handle empty input",
            "feat(ui): add zoom",
            "fix(api)!: change response format",
            "feat(ui): add search",
            "docs: update the guide",
        ]
        expected = (
            "## 2.0.0\n"
            "\n### Breaking Changes\n\n"
            "- **api:** change response format\n"
            "\n### Features\n\n"
            "- **ui:** add search\n"
            "- **ui:** add zoom\n"
            "\n### Fixes\n\n"
            "- handle empty input\n"
            "\n### Other Changes\n\n"
            "- miscellaneous update\n"
            "- update the guide\n"
        )
        release = build_changelog("1.2.3", (message for message in commits))
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(release.markdown, expected)
        self.assertEqual(render_changelog("2.0.0", reversed(commits)), expected)

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(render_changelog("0.4.0", ["\n"]), "## 0.4.0\n")
        self.assertEqual(
            render_changelog("0.4.1", ["fix: handle *literal* <input>"]),
            "## 0.4.1\n\n### Fixes\n\n- handle \\*literal\\* &lt;input&gt;\n",
        )
