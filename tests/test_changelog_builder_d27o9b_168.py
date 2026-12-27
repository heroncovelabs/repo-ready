import unittest

from repo_ready.changelog_builder_d27o9b_168 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit, ConventionalCommit(subject="handle empty input", type="fix")
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: the `extends` key\n"
            "is no longer supported\n"
            "Reviewed-by: Z\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `extends` key is no longer supported"
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output order changed")

    def test_lowercase_breaking_footer_is_ignored(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a real footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "feat:missing space",
            "feat(): empty scope",
            "feat: ",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_empty_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_major_bump_for_breaking_change(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat!: b"]), "2.0.0")

    def test_major_bump_for_breaking_footer(self) -> None:
        commits = ["fix: a\n\nBREAKING CHANGE: removed flag"]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_minor_bump_for_feature(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat(cli): b"]), "1.5.0")

    def test_patch_bump_for_fix_and_perf(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a"]), "1.4.3")
        self.assertEqual(next_version("1.4.2", ["perf: faster"]), "1.4.3")

    def test_no_bump_without_releasable_commits(self) -> None:
        commits = ["docs: readme", "chore: deps", "Random message"]
        self.assertEqual(next_version("1.4.2", commits), "1.4.2")
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_pre_1_0_breaking_change_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.7", ["feat!: redesign"]), "0.4.0")
        commits = ["fix: x\n\nBREAKING CHANGE: y"]
        self.assertEqual(next_version("0.0.1", commits), "0.1.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.3.7", ["feat: new"]), "0.4.0")
        self.assertEqual(next_version("0.3.7", ["fix: bug"]), "0.3.8")

    def test_accepts_parsed_commits_and_v_prefix(self) -> None:
        self.assertEqual(next_version("v2.0.0", [parse_commit("feat: x")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(parser): handle tabs",
        "feat: add --json flag",
        "Update README",
        "feat(api)!: rename endpoints",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now error",
        "feat(cli): colour output",
        "fix: off-by-one",
    ]

    EXPECTED = (
        "## 1.0.0 (2026-01-02)\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- empty files now error\n"
        "- **api:** rename endpoints\n"
        "\n"
        "### Features\n"
        "\n"
        "- add --json flag\n"
        "- **cli:** colour output\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- off-by-one\n"
        "- **parser:** handle tabs\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- bump deps\n"
    )

    def test_grouped_and_ordered_output(self) -> None:
        notes = render_release_notes("1.0.0", self.COMMITS, date="2026-01-02")
        self.assertEqual(notes, self.EXPECTED)

    def test_output_is_independent_of_input_order(self) -> None:
        commits = reversed(self.COMMITS)
        notes = render_release_notes("1.0.0", commits, date="2026-01-02")
        self.assertEqual(notes, self.EXPECTED)

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix(io): close handles"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- **io:** close handles\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
