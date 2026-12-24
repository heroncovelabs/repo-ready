import unittest

from repo_ready.changelog_builder_d24e1_038 import (
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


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

    def test_type_is_lowercased_and_empty_scope_dropped(self) -> None:
        commit = parse_commit("Feat(): add thing")
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: the old YAML keys\n"
            "are no longer read\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the old YAML keys are no longer read")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_footer_without_text_is_still_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING CHANGE:")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: no").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "feat:missing space", "fix(: bad", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Merge branch 'x'\n\nbody").subject, "Merge branch 'x'")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Tweak stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertIsNone(bump_level(["docs: typo", "Random commit"]))
        self.assertEqual(bump_level(["fix: a", "chore: b"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: a", "fix: b\n\nBREAKING CHANGE: c"]), "major")

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["chore: a", "Merge x"]), "1.2.3")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["docs: update\n\nBREAKING CHANGE: renamed docs URL"]
        self.assertEqual(next_version("2.4.1", commits), "3.0.0")

    def test_pre_1_0_versions(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(cli)!: rename flags"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["style: a"]), "0.4.2")
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_prefix_and_parsed_commits(self) -> None:
        self.assertEqual(next_version("v1.0.0", [parse_commit("feat: a")]), "v1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "abc"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(io): close file handles",
        "Update README",
        "feat(cli): add --json flag",
        "feat: add config loader",
        "refactor(api)!: drop v1 routes\n\nBREAKING CHANGE: use /v2 instead",
        "fix: off-by-one in pager",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop v1 routes — use /v2 instead\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json flag\n"
            "- add config loader\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **io:** close file handles\n"
            "- off-by-one in pager\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **chore(deps):** bump lib\n"
            "- Update README\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n")


if __name__ == "__main__":
    unittest.main()
