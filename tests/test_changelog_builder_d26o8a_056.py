import unittest

from repo_ready.changelog_builder_d26o8a_056 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)

    def test_type_is_normalized_to_lower_case(self) -> None:
        self.assertEqual(parse_commit("Feat(api): x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop legacy loader")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(api): new auth flow\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "Reviewed-by: someone\n"
            "BREAKING CHANGE: tokens issued before\n"
            "  this release are rejected\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "tokens issued before this release are rejected")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: config key renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config key renamed")

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): empty scope", "WIP"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_breaking_footer_ignored_for_non_conventional(self) -> None:
        commit = parse_commit("Merge branch\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertIsNone(bump_level(["docs: typo", "Update README"]))
        self.assertEqual(bump_level(["docs: typo", "perf: faster"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: b", "chore!: c"]), "major")

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(x): b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b\n\nBREAKING CHANGE: c"]), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: deps", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat(api)!: remove v1"]), "0.5.0")
        self.assertEqual(next_version("0.0.3", ["fix: x\n\nBREAKING CHANGE: y"]), "0.1.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat: add"]), "0.5.0")
        self.assertEqual(next_version("0.4.7", ["fix: repair"]), "0.4.8")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: x")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs(readme): clarify install",
        "fix(parser): handle tabs",
        "feat(cli): add --json flag",
        "Update CONTRIBUTING",
        "feat: support config files",
        "feat(api)!: remove v1 endpoints\n\nBREAKING CHANGE: clients must use /v2",
        "fix: off-by-one in pager",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 1.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove v1 endpoints\n"
            "  - clients must use /v2\n"
            "\n"
            "### Features\n"
            "\n"
            "- support config files\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- off-by-one in pager\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update CONTRIBUTING\n"
            "- docs(readme): clarify install\n"
        )
        self.assertEqual(render_release_notes("1.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
