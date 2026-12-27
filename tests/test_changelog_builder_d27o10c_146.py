import unittest

from repo_ready.changelog_builder_d27o10c_146 import (
    ConventionalCommit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support scopes\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support scopes")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "  instead of INI.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "config files must be TOML instead of INI."
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_footer_text_in_header_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: mention BREAKING CHANGE: policy")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "fix:missing space", "feat(): ", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update things\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")
        self.assertEqual(
            next_version("v1.2.3", ["docs: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Merge branch x"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertIsNone(bump_level(["chore: a"]))

    def test_pre_one_zero_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: removed b"]), "0.5.0"
        )
        self.assertEqual(bump_level(["feat!: a"], "0.1.0"), "minor")

    def test_one_zero_zero_uses_stable_rules(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: a"]), "2.0.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: a")]), "2.1.0")


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat(parser): support scopes",
        "fix: crash on empty file",
        "feat(api)!: remove legacy endpoint",
        "feat: add json output\n\nBREAKING CHANGE: output format changed",
        "feat(api): add pagination",
    ]

    EXPECTED = (
        "## 2.0.0\n"
        "\n"
        "### ⚠ BREAKING CHANGES\n"
        "\n"
        "- output format changed\n"
        "- **api:** remove legacy endpoint\n"
        "\n"
        "### Features\n"
        "\n"
        "- **api:** add pagination\n"
        "- **parser:** support scopes\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- crash on empty file\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Merge pull request #7\n"
        "- **deps:** chore: bump lib\n"
    )

    def test_grouped_and_ordered(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), self.EXPECTED)

    def test_deterministic_regardless_of_order(self) -> None:
        reversed_notes = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(reversed_notes, self.EXPECTED)

    def test_omits_empty_sections(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )

    def test_build_release(self) -> None:
        version, notes = build_release("1.4.0", self.COMMITS)
        self.assertEqual(version, "2.0.0")
        self.assertEqual(notes, self.EXPECTED)


if __name__ == "__main__":
    unittest.main()
