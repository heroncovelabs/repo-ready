import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d25o6b_183 import (
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages):
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit("fix", None, "handle empty input", False, None, True))

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased_and_scope_stripped(self) -> None:
        commit = parse_commit("Feat( api ): add endpoint")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")

    def test_empty_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("chore(): tidy").scope)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop legacy loader")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "core")

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config format\n\nBody text.\n\nBREAKING CHANGE: config.yml is no longer read"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config.yml is no longer read")

    def test_breaking_change_hyphen_footer_with_continuation(self) -> None:
        message = "fix: x\n\nBREAKING-CHANGE: the CLI\n  now exits 2 on error\nRefs: #12"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the CLI now exits 2 on error")

    def test_footer_in_subject_line_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: mention BREAKING CHANGE: policy")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "mention BREAKING CHANGE: policy")

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Update README\n\nmore details")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.type, "")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update README")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_message(self) -> None:
        commit = parse_commit("   ")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.subject, "")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("fix: a").type = "feat"


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertIsNone(bump_level(_parse_all("docs: a", "Merge branch")))
        self.assertEqual(bump_level(_parse_all("fix: a", "docs: b")), "patch")
        self.assertEqual(bump_level(_parse_all("fix: a", "feat: b")), "minor")
        self.assertEqual(bump_level(_parse_all("feat: a", "chore!: b")), "major")

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", _parse_all("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _parse_all("fix: a", "feat: b")), "1.3.0")
        self.assertEqual(next_version("1.2.3", _parse_all("feat!: a")), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = _parse_all("fix: a\n\nBREAKING CHANGE: removed flag")
        self.assertEqual(next_version("2.4.1", commits), "3.0.0")

    def test_pre_one_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", _parse_all("feat(api)!: rename")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _parse_all("fix: x\n\nBREAKING CHANGE: y")), "0.5.0")

    def test_pre_one_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", _parse_all("feat: a")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _parse_all("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.0.1", _parse_all("fix: a")), "0.0.2")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.0.0", _parse_all("docs: a", "WIP")), "1.0.0")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_v_prefix_is_preserved(self) -> None:
        self.assertEqual(next_version("v1.9.0", _parse_all("feat: a")), "v1.10.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "", None):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_and_ordered(self) -> None:
        commits = _parse_all(
            "chore: bump deps",
            "fix(io): close file handles",
            "Merge pull request #7",
            "feat(cli): add --json",
            "feat!: drop python 3.8",
            "fix: typo\n\nBREAKING CHANGE: `run` renamed to `start`",
            "feat: add cache",
        )
        expected = (
            "## 1.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- `run` renamed to `start`\n"
            "- drop python 3.8\n"
            "\n"
            "### Features\n"
            "\n"
            "- add cache\n"
            "- **cli:** add --json\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **io:** close file handles\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- bump deps\n"
        )
        self.assertEqual(render_release_notes("1.0.0", commits, date="2026-01-02"), expected)

    def test_output_is_independent_of_commit_order(self) -> None:
        commits = _parse_all("feat(b): two", "feat(a): one", "fix: three", "docs: four")
        self.assertEqual(
            render_release_notes("0.2.0", commits),
            render_release_notes("0.2.0", list(reversed(commits))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
