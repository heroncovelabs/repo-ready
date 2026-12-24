import unittest

from repo_ready.changelog_builder_m23_a02 import (
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support nested scopes\n\nMore detail.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested scopes")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoints")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: config.yml is no longer read;\n"
            "use config.toml instead\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note,
            "config.yml is no longer read; use config.toml instead",
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_footer_text_in_header_is_not_breaking(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: footers")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "fix:missing space", "feat(): empty", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def test_major_minor_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Random commit"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["perf(db): faster"]), "1.2.4")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: rework"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_prefix_preserved_and_invalid_rejected(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["feat: a"]), "v1.1.0")
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix: crash on start",
        "Update README",
        "feat(cli): add --json",
        "feat(api)!: remove v1",
        "fix(auth): token refresh",
        "feat: add search",
        "perf: cache results\n\nBREAKING CHANGE: cache dir moved",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-31")
        expected = (
            "## 2.0.0 (2026-01-31)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- cache results (cache dir moved)\n"
            "- **api:** remove v1\n"
            "\n"
            "### Features\n"
            "\n"
            "- add search\n"
            "- **cli:** add --json\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on start\n"
            "- **auth:** token refresh\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- chore(deps): bump lib\n"
        )
        self.assertEqual(notes, expected)

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )


if __name__ == "__main__":
    unittest.main()
