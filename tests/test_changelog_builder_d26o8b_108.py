import unittest

from repo_ready.changelog_builder_d26o8b_108 import (
    ConventionalCommit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit("fix", None, "handle empty input", False, (), True),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support nested scopes\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested scopes")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking_with_subject_as_note(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ("drop v1 endpoints",))

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Replaces the INI reader.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "  and live at the repo root\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("config files must be TOML and live at the repo root",))

    def test_hyphenated_footer_overrides_bang_note(self) -> None:
        commit = parse_commit("fix!: tighten validation\n\nBREAKING-CHANGE: rejects blank names")
        self.assertEqual(commit.breaking_notes, ("rejects blank names",))

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "fix:missing space", "(scope): no type", "feat(): empty", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_breaking_footer_ignored_for_non_conventional(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["docs: typo", "feat: x", "fix: y"]), "minor")
        self.assertEqual(bump_level(["fix: y", "chore!: drop py3.8"]), "major")
        self.assertEqual(bump_level(["fix(io): y"]), "patch")
        self.assertIsNone(bump_level(["docs: typo", "Random message"]))
        self.assertIsNone(bump_level([]))

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a"]), "1.4.3")
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat: b"]), "1.5.0")
        self.assertEqual(next_version("1.4.2", ["feat: b", "fix: c\n\nBREAKING CHANGE: d"]), "2.0.0")
        self.assertEqual(next_version("1.4.2", ["chore: deps", "WIP"]), "1.4.2")

    def test_pre_1_0_bumps_shift_down(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat!: rework api"]), "0.5.0")
        self.assertEqual(next_version("0.4.1", ["feat: add flag"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: bug"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["docs: readme"]), "0.4.1")
        self.assertEqual(next_version("0.0.3", ["refactor: x\n\nBREAKING CHANGE: y"]), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "Merge pull request #7",
        "fix(cli): exit code on error",
        "docs(readme): usage",
        "feat(api)!: remove legacy route",
        "feat: add export",
        "fix: off-by-one",
        "chore: deps\n\nBREAKING CHANGE: requires Python 3.11",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- requires Python 3.11\n"
            "- **api:** remove legacy route\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** remove legacy route\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- off-by-one\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- chore: deps\n"
            "- docs: **readme:** usage\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.MESSAGES),
            render_release_notes("1.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(render_release_notes("1.0.1", ["fix: a"]), "## 1.0.1\n\n### Bug Fixes\n\n- a\n")
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_build_release(self) -> None:
        version, notes = build_release("0.9.0", iter(["feat(ui): dark mode"]))
        self.assertEqual(version, "0.9.1")
        self.assertEqual(notes, "## 0.9.1\n\n### Features\n\n- **ui:** dark mode\n")


if __name__ == "__main__":
    unittest.main()
