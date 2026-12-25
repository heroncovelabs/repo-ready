import unittest

from repo_ready.changelog_builder_d25o3_120 import (
    MAJOR,
    MINOR,
    PATCH,
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages):
    return [parse_commit(message) for message in messages]


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support tables")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support tables")
        self.assertFalse(commit.breaking)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n\nLonger body.\n\nBREAKING CHANGE: config keys are\nnow snake_case\n"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config keys are now snake_case")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output order changed")

    def test_footer_in_subject_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: footers").breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main' into dev\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertEqual(commit.subject, "Merge branch 'main' into dev")
        self.assertFalse(commit.breaking)

    def test_malformed_headers_are_non_conventional(self) -> None:
        for message in ("fix:missing space", "feat(): empty scope", "feat:  ", "", "chore(a b): x"):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).conventional)


class VersionTests(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertIsNone(bump_level(_parse_all("docs: readme", "chore: deps", "wip")))
        self.assertEqual(bump_level(_parse_all("docs: readme", "perf: faster")), PATCH)
        self.assertEqual(bump_level(_parse_all("fix: a", "feat: b", "fix: c")), MINOR)
        self.assertEqual(bump_level(_parse_all("fix: a", "chore!: drop py3.8")), MAJOR)

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", _parse_all("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _parse_all("feat: a", "fix: b")), "1.3.0")
        self.assertEqual(next_version("v1.2.3", _parse_all("feat!: a")), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", _parse_all("fix: a\n\nBREAKING CHANGE: b")), "2.0.0"
        )

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", _parse_all("feat(api)!: rename")), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", _parse_all("fix: a\n\nBREAKING CHANGE: gone")), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", _parse_all("feat: a")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _parse_all("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.0.1", _parse_all("feat!: a")), "0.1.0")

    def test_no_release_keeps_base(self) -> None:
        self.assertEqual(next_version("v2.0.0", _parse_all("docs: a", "random")), "2.0.0")
        self.assertEqual(next_version("2.0.0", []), "2.0.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class RenderReleaseNotesTests(unittest.TestCase):
    MESSAGES = (
        "fix(cli): exit code on error",
        "chore: bump deps",
        "feat(parser): support tables",
        "Update README",
        "feat: add --json flag",
        "fix: crash on empty file",
        "refactor(api)!: drop v1 endpoints",
        "feat(config): new loader\n\nBREAKING CHANGE: keys are snake_case",
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", _parse_all(*self.MESSAGES))
        expected = "\n".join(
            [
                "## 2.0.0",
                "",
                "### Breaking Changes",
                "",
                "- **api:** drop v1 endpoints",
                "- **config:** new loader - keys are snake_case",
                "",
                "### Features",
                "",
                "- add --json flag",
                "- **parser:** support tables",
                "",
                "### Bug Fixes",
                "",
                "- crash on empty file",
                "- **cli:** exit code on error",
                "",
                "### Other Changes",
                "",
                "- Update README",
                "- bump deps",
                "",
            ]
        )
        self.assertEqual(notes, expected)

    def test_independent_of_commit_order(self) -> None:
        commits = _parse_all(*self.MESSAGES)
        self.assertEqual(
            render_release_notes("2.0.0", commits),
            render_release_notes("2.0.0", list(reversed(commits))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n")


if __name__ == "__main__":
    unittest.main()
