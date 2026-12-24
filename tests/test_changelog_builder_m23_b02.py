import unittest

from repo_ready.changelog_builder_m23_b02 import (
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config format\n\n"
            "Body text.\n\n"
            "BREAKING CHANGE: the old YAML keys\n"
            "are no longer read\n"
            "Refs: #42"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the old YAML keys are no longer read"
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_breaking_footer_must_not_be_in_header(self) -> None:
        commit = parse_commit("docs: mention BREAKING CHANGE: policy")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main' into topic\n\nDetails")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Merge branch 'main' into topic")

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:typo").conventional)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(_parse_all("docs: x", "Random")), None)
        self.assertEqual(bump_level(_parse_all("perf: x")), "patch")
        self.assertEqual(bump_level(_parse_all("fix: x", "feat: y")), "minor")
        self.assertEqual(
            bump_level(_parse_all("feat: y", "chore!: z")), "major"
        )

    def test_major_minor_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", _parse_all("fix: a")), "1.2.4")
        self.assertEqual(
            next_version("1.2.3", _parse_all("fix: a", "feat: b")), "1.3.0"
        )
        self.assertEqual(
            next_version("1.2.3", _parse_all("fix: a\n\nBREAKING CHANGE: b")),
            "2.0.0",
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = _parse_all("docs: readme", "Update stuff")
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(
            next_version("0.4.2", _parse_all("feat(api)!: rename")), "0.5.0"
        )
        self.assertEqual(
            next_version("0.4.2", _parse_all("fix: a\n\nBREAKING CHANGE: b")),
            "0.5.0",
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", _parse_all("feat: a")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _parse_all("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.0.1", _parse_all("fix: a")), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_and_ordered_sections(self) -> None:
        commits = _parse_all(
            "chore: bump deps",
            "fix(cli): exit code on error",
            "feat(parser): support arrays",
            "Some legacy commit",
            "feat: add --json flag",
            "feat(api)!: drop v1\n\nBREAKING CHANGE: v1 endpoints removed",
        )
        self.assertEqual(
            render_release_notes("2.0.0", commits),
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n"
            "- **api:** v1 endpoints removed\n\n"
            "### Features\n\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n\n"
            "### Bug Fixes\n\n"
            "- **cli:** exit code on error\n\n"
            "### Other Changes\n\n"
            "- Some legacy commit\n"
            "- bump deps\n",
        )

    def test_output_independent_of_input_order(self) -> None:
        commits = _parse_all("fix: b", "feat: a", "fix(x): c", "docs!: d")
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", list(reversed(commits))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []),
            "## 1.0.0\n\nNo notable changes.\n",
        )


if __name__ == "__main__":
    unittest.main()
