import unittest

from repo_ready.changelog_builder_d24a6_026 import (
    Commit,
    build_release,
    bump_kind,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Explain the change.\n"
            "\n"
            "Reviewed-by: Alice\n"
            "BREAKING CHANGE: the `extends` key\n"
            "  is no longer supported\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `extends` key is no longer supported"
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output changed")

    def test_breaking_text_in_body_prose_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main'",
            "fix:missing space",
            "feat(): empty scope",
            "feat: ",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)

    def test_non_conventional_keeps_first_line(self) -> None:
        commit = parse_commit("Update README\n\nBREAKING CHANGE: ignored")
        self.assertEqual(commit.subject, "Update README")
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: d\n\nBREAKING CHANGE: moved docs"]), "2.0.0"
        )

    def test_no_releasable_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: d", "Merge stuff"]), "1.2.3")
        self.assertIsNone(bump_kind("1.2.3", ["chore: c"]))
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rework"]), "0.5.0")
        self.assertEqual(bump_kind("0.4.2", ["feat(api)!: rework"]), "minor")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: new"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: bug"]), "0.0.2")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v2.0.0", ["fix: a"]), "2.0.1")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat: add export",
        "feat(api)!: remove legacy route",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(cli): add --json flag",
    ]

    EXPECTED = (
        "## 2.0.0\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- crash on empty file\n"
        "  - BREAKING CHANGE: empty files now raise\n"
        "- **api:** remove legacy route\n"
        "\n"
        "### Features\n"
        "\n"
        "- add export\n"
        "- **cli:** add --json flag\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Merge pull request #7\n"
        "- **deps:** bump lib (chore)\n"
    )

    def test_grouped_and_ordered(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), self.EXPECTED)

    def test_independent_of_input_order(self) -> None:
        reversed_notes = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(reversed_notes, self.EXPECTED)

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_build_release(self) -> None:
        result = build_release("1.4.0", self.COMMITS)
        self.assertEqual(result["bump"], "major")
        self.assertEqual(result["version"], "2.0.0")
        self.assertEqual(result["notes"], self.EXPECTED)

    def test_build_release_pre_1_0(self) -> None:
        result = build_release("0.3.1", ["feat!: new storage", "fix: typo"])
        self.assertEqual(result["bump"], "minor")
        self.assertEqual(result["version"], "0.4.0")
        self.assertTrue(result["notes"].startswith("## 0.4.0\n\n### Breaking Changes\n"))


if __name__ == "__main__":
    unittest.main()
