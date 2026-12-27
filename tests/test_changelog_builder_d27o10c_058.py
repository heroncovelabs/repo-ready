import unittest

from repo_ready.changelog_builder_d27o10c_058 import (
    ConventionalCommit,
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

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: the `extends` key\n"
            "is no longer supported\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the `extends` key is no longer supported"
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_footer_token_must_be_upper_case(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "feat:missing space",
            "fix(): empty scope",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertFalse(commit.breaking)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Big rewrite\n\nBREAKING CHANGE: everything")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Big rewrite")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["perf: a"]), "patch")
        self.assertEqual(bump_level(["feat: a", "fix!: b"]), "major")
        self.assertIsNone(bump_level(["chore: a", "Update docs"]))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat: b"]), "1.3.0")
        self.assertEqual(
            next_version("1.2.3", ["feat: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_no_release_worthy_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Tidy up"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: break it"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: repair"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat: add"]), "0.0.2")

    def test_accepts_parsed_commits(self) -> None:
        commits = [parse_commit("feat(cli): flag")]
        self.assertEqual(next_version("2.0.0", commits), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(parser): handle tabs",
        "feat: add export",
        "Update README",
        "feat(api)!: remove legacy routes",
        "fix: crash on empty file",
        "feat(cli): add --json\n\nBREAKING CHANGE: output format changed",
        "feat(cli): add --quiet",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("1.0.0", self.COMMITS, date="2026-01-02")
        self.assertEqual(
            notes,
            "## 1.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy routes\n"
            "- **cli:** output format changed\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **cli:** add --quiet\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: one"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- one\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
