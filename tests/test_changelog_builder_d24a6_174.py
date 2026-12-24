import unittest

from repo_ready.changelog_builder_d24a6_174 import (
    MAJOR,
    MINOR,
    PATCH,
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTest(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(type="fix", scope=None, subject="handle empty input", breaking=False),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(cli): add --json flag\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config format\n\nBody.\n\nBREAKING CHANGE: config.yml is no longer read"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("config.yml is no longer read",))

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("output order changed",))

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Update README\n\nBREAKING CHANGE: ignored here")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.type, "")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update README")
        self.assertFalse(commit.breaking)

    def test_malformed_headers_are_non_conventional(self) -> None:
        for message in ("feat:missing space", "feat(): empty scope", "feat: ", "", "fix(a)(b): x"):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).conventional)


class NextVersionTest(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "docs: b"]), PATCH)
        self.assertEqual(bump_level(["fix: a", "feat: b"]), MINOR)
        self.assertEqual(bump_level(["feat: a", "chore!: b"]), MAJOR)
        self.assertIsNone(bump_level(["docs: a", "Merge branch main"]))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat: b\n\nBREAKING CHANGE: c"]), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "WIP"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.0.3", ["docs: a"]), "0.0.3")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat(x): y")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "1.2.3-rc.1", "abc"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                next_version(version, ["fix: a"])


class RenderReleaseNotesTest(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "Merge pull request #7",
        "fix(parser): handle tabs",
        "feat: add export",
        "feat(cli)!: rename --out",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(api): add pagination",
        "",
    ]

    def test_grouped_output(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- empty files now raise\n"
            "- **cli:** rename --out\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- **deps:** chore: bump lib\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_output_is_independent_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS),
            render_release_notes("1.0.0", list(reversed(self.COMMITS))),
        )

    def test_ties_on_scope_and_subject_are_ordered(self) -> None:
        commits = ["docs: tidy", "chore: tidy"]
        expected = "## 1.0.1\n\n### Other Changes\n\n- chore: tidy\n- docs: tidy\n"
        self.assertEqual(render_release_notes("1.0.1", commits), expected)
        self.assertEqual(render_release_notes("1.0.1", list(reversed(commits))), expected)

    def test_empty_groups_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
