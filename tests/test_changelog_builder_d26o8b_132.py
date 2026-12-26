import unittest

from repo_ready.changelog_builder_d26o8b_132 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.is_conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat(ui): add dark mode").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoints")
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "Reviewed-by: Alice\n"
            "BREAKING CHANGE: the `extends` key is no longer\n"
            "supported in config files\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes,
            ("the `extends` key is no longer supported in config files",),
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("output order changed",))

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a real footer")
        self.assertFalse(commit.breaking)

    def test_crlf_line_endings(self) -> None:
        commit = parse_commit("fix(io): flush\r\n\r\nBREAKING CHANGE: sync writes\r\n")
        self.assertEqual(commit.scope, "io")
        self.assertEqual(commit.breaking_notes, ("sync writes",))

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "feat:missing space",
            "feat(): empty scope",
            "fix: ",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.is_conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())


class NextVersionTests(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: x\n\nBREAKING CHANGE: renamed"]), "2.0.0"
        )

    def test_no_releasable_changes_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "chore(deps): y", "WIP"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat(api)!: remove v1"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.7", ["fix: a\n\nBREAKING CHANGE: different output"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat: add"]), "0.5.0")
        self.assertEqual(next_version("0.4.7", ["fix: repair"]), "0.4.8")
        self.assertEqual(next_version("0.0.3", ["fix: repair"]), "0.0.4")

    def test_non_conventional_breaking_footer_is_ignored(self) -> None:
        self.assertEqual(next_version("1.0.0", ["Oops\n\nBREAKING CHANGE: x"]), "1.0.0")

    def test_accepts_parsed_commits(self) -> None:
        commits = [parse_commit("feat: x")]
        self.assertEqual(next_version("2.0.0", commits), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "1.2.3-rc.1", "01.2.3", ""):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class RenderReleaseNotesTests(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): support arrays",
        "fix: crash on empty file",
        "feat(api)!: remove v1 endpoints\n\nBREAKING CHANGE: v1 clients must migrate",
        "feat: add --json flag",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-02")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove v1 endpoints\n"
            "  - v1 clients must migrate\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- chore(deps): bump lib\n"
            "- Update README\n",
        )

    def test_output_is_independent_of_commit_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix: a")])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_commit_dataclass_is_accepted(self) -> None:
        commit = ConventionalCommit(header="perf: faster", type="perf", scope=None, subject="faster")
        self.assertIn("### Other Changes\n\n- perf: faster\n", render_release_notes("1.0.0", [commit]))


if __name__ == "__main__":
    unittest.main()
