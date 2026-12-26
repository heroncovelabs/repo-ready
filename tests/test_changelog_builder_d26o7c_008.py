import unittest

from repo_ready.changelog_builder_d26o7c_008 import (
    ParsedCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ParsedCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "and live in the project root\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.subject, "new config loader")
        self.assertEqual(commit.breaking_note, "config files must be TOML and live in the project root")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_footer_text_in_header_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "fix typo", "feat:missing space", "feat(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)

    def test_non_conventional_keeps_first_line(self) -> None:
        self.assertEqual(parse_commit("Update README\n\ndetails").subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "chore: b\n\nBREAKING CHANGE: c"]), "2.0.0")

    def test_bang_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat(api)!: remove"]), "2.0.0")

    def test_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat(cli): b"]), "1.5.0")

    def test_fix_and_perf_bump_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a"]), "1.4.3")
        self.assertEqual(next_version("1.4.2", ["perf: a"]), "1.4.3")

    def test_no_release_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.4.2", ["docs: a", "Merge branch 'x'"]), "1.4.2")
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.7", ["feat!: rewrite"]), "0.4.0")
        self.assertEqual(next_version("0.3.7", ["fix: a\n\nBREAKING CHANGE: b"]), "0.4.0")

    def test_zero_x_feat_and_fix(self) -> None:
        self.assertEqual(next_version("0.3.7", ["feat: a"]), "0.4.0")
        self.assertEqual(next_version("0.3.7", ["fix: a"]), "0.3.8")

    def test_zero_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "1.2.3-rc.1", "01.2.3", "abc"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                next_version(version, [])

    def test_bump_level(self) -> None:
        self.assertIsNone(bump_level([]))
        self.assertEqual(bump_level([parse_commit("fix: a"), parse_commit("feat: b")]), "minor")


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump lib",
        "fix(parser): handle tabs",
        "Merge pull request #3",
        "feat: add export",
        "feat(cli)!: rename flags",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(api): add pagination",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- empty files now raise\n"
            "- **cli:** rename flags\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #3\n"
            "- **deps:** chore: bump lib\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            render_release_notes("2.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", ["", "  "]), "## 1.0.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
