import unittest

from repo_ready.changelog_builder_d25o3_144 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support nested scopes\n\nMore detail.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested scopes")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoints")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: config keys are now\n"
            "snake_case\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config keys are now snake_case")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_footer_text_in_header_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: usage")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): ", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch main\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Merge branch main")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(cli): b"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: b"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: removed"]), "0.5.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: a")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(parser): handle tabs",
        "Update README",
        "feat: add export",
        "fix: crash on empty file",
        "feat(cli)!: rename --out flag",
        "perf: faster scan\n\nBREAKING CHANGE: cache format changed",
        "feat(api): add pagination",
    ]

    EXPECTED = (
        "## 2.0.0 - 2026-12-25\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- faster scan — cache format changed\n"
        "- **cli:** rename --out flag\n"
        "\n"
        "### Features\n"
        "\n"
        "- add export\n"
        "- **api:** add pagination\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- crash on empty file\n"
        "- **parser:** handle tabs\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- chore(deps): bump lib\n"
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-25")
        self.assertEqual(notes, self.EXPECTED)

    def test_deterministic_regardless_of_input_order(self) -> None:
        reversed_notes = render_release_notes(
            "2.0.0", list(reversed(self.COMMITS)), date="2026-12-25"
        )
        self.assertEqual(reversed_notes, self.EXPECTED)

    def test_empty_groups_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
