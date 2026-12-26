import unittest

from repo_ready.changelog_builder_d26o8a_008 import (
    ConventionalCommit,
    build_release,
    compute_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_note, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Loads settings from TOML.\n"
            "\n"
            "BREAKING CHANGE: the INI format is no longer read\n"
            "and must be converted.\n"
            "Refs: #42"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note,
            "the INI format is no longer read\nand must be converted.",
        )
        self.assertEqual(commit.body, "Loads settings from TOML.")
        self.assertEqual(
            commit.footers,
            (
                ("BREAKING CHANGE", "the INI format is no longer read\nand must be converted."),
                ("Refs", "#42"),
            ),
        )

    def test_hyphenated_breaking_footer_and_crlf(self) -> None:
        commit = parse_commit("fix: tweak\r\n\r\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output order changed")

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: nope")
        self.assertFalse(commit.breaking)

    def test_body_without_footers(self) -> None:
        commit = parse_commit("docs: explain\n\nFirst paragraph.\n\nSecond one.")
        self.assertEqual(commit.body, "First paragraph.\n\nSecond one.")
        self.assertEqual(commit.footers, ())

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): empty scope",
            "Merge branch 'main' into dev",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Rewrite stuff\n\nBREAKING CHANGE: everything")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)


class NextVersionTests(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["fix: a\n\nBREAKING CHANGE: removed flag"]
        self.assertEqual(compute_bump("1.4.0", commits), "major")
        self.assertEqual(next_version("1.4.0", commits), "2.0.0")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(compute_bump("0.4.2", ["feat!: redo"]), "minor")
        self.assertEqual(next_version("0.4.2", ["feat!: redo"]), "0.5.0")

    def test_pre_1_0_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: repair"]), "0.4.3")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = ["docs: typo", "Update README", "chore(deps): bump"]
        self.assertIsNone(compute_bump("1.0.0", commits))
        self.assertEqual(next_version("1.0.0", commits), "1.0.0")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_accepts_v_prefix_and_parsed_commits(self) -> None:
        commits = [parse_commit("feat: x")]
        self.assertEqual(next_version("v2.0.9", commits), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, ["fix: a"])


class RenderReleaseNotesTests(unittest.TestCase):
    COMMITS = [
        "chore: tidy",
        "fix(cli): exit code on error",
        "feat(api): add search",
        "Update README",
        "feat: dark mode",
        "fix: crash on start\n\nBREAKING CHANGE: config path moved",
        "refactor(core)!: rename module",
        "docs(readme): usage",
    ]

    EXPECTED = (
        "## 1.0.0 (2026-12-26)\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- crash on start — config path moved\n"
        "- **core:** rename module\n"
        "\n"
        "### Features\n"
        "\n"
        "- dark mode\n"
        "- **api:** add search\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- **chore:** tidy\n"
        "- **docs(readme):** usage\n"
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("1.0.0", self.COMMITS, release_date="2026-12-26")
        self.assertEqual(notes, self.EXPECTED)

    def test_deterministic_regardless_of_input_order(self) -> None:
        reversed_notes = render_release_notes(
            "1.0.0", list(reversed(self.COMMITS)), release_date="2026-12-26"
        )
        self.assertEqual(reversed_notes, self.EXPECTED)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: one"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- one\n")

    def test_no_changes(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )


class BuildReleaseTests(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("0.9.0", ["feat(ui): button", "fix: align"])
        self.assertEqual(release.version, "0.9.1")
        self.assertEqual(release.bump, "patch")
        self.assertEqual(
            release.notes,
            "## 0.9.1\n\n### Features\n\n- **ui:** button\n\n### Bug Fixes\n\n- align\n",
        )

    def test_parsed_commit_is_immutable(self) -> None:
        commit = parse_commit("feat: x")
        self.assertIsInstance(commit, ConventionalCommit)
        with self.assertRaises(AttributeError):
            commit.subject = "y"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
