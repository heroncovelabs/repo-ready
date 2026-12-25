import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d25o2_083 import (
    MAJOR,
    MINOR,
    PATCH,
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_conventional_commit(self) -> None:
        commit = parse_commit("feat: add export command")
        self.assertEqual(commit, Commit(subject="add export command", type="feat"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input\n\nLonger body text.")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat(ui): dark mode").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: config keys are now\n"
            "case sensitive\n"
            "Reviewed-by: Sam\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config keys are now case sensitive")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_breaking_text_in_body_prose_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat add thing", "fix(: broken", "feat:missing space"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_invalid_messages(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("   \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("feat: x").subject = "y"  # type: ignore[misc]


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "docs: b"]), PATCH)
        self.assertEqual(bump_level(["fix: a", "feat: b"]), MINOR)
        self.assertEqual(bump_level(["feat: a", "chore!: b"]), MAJOR)
        self.assertIsNone(bump_level(["docs: a", "Merge branch main", "chore(ci): b"]))

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a"]), "1.4.3")
        self.assertEqual(next_version("1.4.2", ["perf: a"]), "1.4.3")
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat(cli): b"]), "1.5.0")
        self.assertEqual(next_version("1.4.2", ["feat: a", "fix: b\n\nBREAKING CHANGE: c"]), "2.0.0")

    def test_no_bump_returns_base(self) -> None:
        self.assertEqual(next_version("1.4.2", ["docs: a", "WIP"]), "1.4.2")
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_pre_1_0_bumps_shift_down(self) -> None:
        self.assertEqual(next_version("0.3.1", ["feat!: a"]), "0.4.0")
        self.assertEqual(next_version("0.3.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.4.0")
        self.assertEqual(next_version("0.3.1", ["feat: a"]), "0.3.2")
        self.assertEqual(next_version("0.3.1", ["fix: a"]), "0.3.2")
        self.assertEqual(next_version("0.0.0", ["feat: a"]), "0.0.1")
        self.assertEqual(next_version("0.3.1", ["docs: a"]), "0.3.1")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: a")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "1.2.3-rc.1", "01.2.3", "", None):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs: update guide",
        "fix(parser): handle tabs",
        "feat(cli): add --json flag",
        "Merge pull request #12",
        "feat(api)!: remove legacy route",
        "fix: crash on start\n\nBREAKING CHANGE: requires Python 3.10",
        "feat: colour output",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- crash on start (requires Python 3.10)\n"
            "- **api:** remove legacy route\n"
            "\n"
            "### Features\n"
            "\n"
            "- colour output\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #12\n"
            "- docs: update guide\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS)
        self.assertEqual(render_release_notes("2.0.0", list(reversed(self.COMMITS))), notes)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
