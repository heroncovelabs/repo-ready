import unittest

from repo_ready.changelog_builder_d24a6_162 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit("fix", None, "handle empty input"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now a list\n"
            "of strings.\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `paths` key is now a list of strings."
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed y")

    def test_footer_in_subject_line_is_not_a_footer(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main'",
            "fix:missing space",
            "feat(): empty scope",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        self.assertFalse(parse_commit("Tidy up\n\nBREAKING CHANGE: no").breaking)


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertIsNone(bump_level([]))
        self.assertEqual(bump_level(["docs: typo"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(
            bump_level(["feat: a", "fix: b\n\nBREAKING CHANGE: c"]), "major"
        )

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["chore: a", "Random commit"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(x): b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: b\n\nBREAKING CHANGE: c"]), "2.0.0"
        )

    def test_no_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertEqual(next_version("0.4.0", []), "0.4.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(parser): handle tabs",
        "feat: add export",
        "Update README",
        "feat(cli)!: rename command",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(api): add pagination",
        "docs(guide): clarify setup",
    ]

    EXPECTED = (
        "## 2.0.0 - 2026-12-24\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **cli:** rename command\n"
        "- empty files now raise\n"
        "\n"
        "### Features\n"
        "\n"
        "- **api:** add pagination\n"
        "- add export\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **parser:** handle tabs\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- chore: bump deps\n"
        "- docs(guide): clarify setup\n"
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-24")
        self.assertEqual(notes, self.EXPECTED)

    def test_deterministic_regardless_of_input_order(self) -> None:
        reversed_notes = render_release_notes(
            "2.0.0", list(reversed(self.COMMITS)), date="2026-12-24"
        )
        self.assertEqual(reversed_notes, self.EXPECTED)

    def test_accepts_parsed_commits_and_omits_empty_sections(self) -> None:
        notes = render_release_notes("0.4.1", [parse_commit("fix: a")])
        self.assertEqual(notes, "## 0.4.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )


if __name__ == "__main__":
    unittest.main()
