import unittest

from repo_ready.changelog_builder_m23_d02 import (
    ConventionalCommit,
    bump_level,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit("fix", None, "handle empty input"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support footers\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support footers")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now required\n"
            "and must be a list.\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now required and must be a list.")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: mention that BREAKING CHANGE: is a footer")
        self.assertFalse(commit.breaking)
        commit = parse_commit("docs: x\n\nwe avoid a BREAKING CHANGE: here")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "feat:missing space", "feat(): empty scope", "fix: ", ""):
            commit = parse_commit(message)
            self.assertFalse(commit.conventional, message)
            self.assertIsNone(commit.type)
            self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nBody").subject, "Update README")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch 'x'\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")
        self.assertEqual(next_version("v1.2.3", ["fix: a\n\nBREAKING CHANGE: c"]), "2.0.0")

    def test_no_release_worthy_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertIsNone(bump_level(["chore: tidy"]))

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: rework"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_pre_1_0_feature_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: new"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat: new"]), "0.0.2")
        self.assertEqual(bump_level(["feat: new"], pre_1_0=True), "patch")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: x")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "Update README",
        "fix(cli): exit code on error",
        "feat(parser): support scopes",
        "docs: clarify install",
        "feat: add --json flag",
        "feat(api)!: remove legacy endpoint",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "chore(deps): bump pytest",
    ]

    EXPECTED = (
        "## 2.0.0 (2026-01-02)\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- empty files now raise\n"
        "- **api:** remove legacy endpoint\n"
        "\n"
        "### Features\n"
        "\n"
        "- add --json flag\n"
        "- **parser:** support scopes\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- **docs:** clarify install\n"
        "- **chore(deps):** bump pytest\n"
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-02")
        self.assertEqual(notes, self.EXPECTED)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS, date="2026-01-02")
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)), date="2026-01-02")
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: one"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- one\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", [""]), "## 1.0.0\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release_pre_1_0(self) -> None:
        result = build_release("0.3.1", ["feat(cli): add flag", "Merge pull request #4"])
        self.assertEqual(result["version"], "0.3.2")
        self.assertEqual(result["bump"], "patch")
        self.assertEqual(
            result["notes"],
            "## 0.3.2\n\n### Features\n\n- **cli:** add flag\n\n### Other Changes\n\n- Merge pull request #4\n",
        )


if __name__ == "__main__":
    unittest.main()
