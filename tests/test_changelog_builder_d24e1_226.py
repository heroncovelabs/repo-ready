import unittest

from repo_ready.changelog_builder_d24e1_226 import (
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
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body paragraph.\n"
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

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nThis mentions a BREAKING CHANGE: inline")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Merge branch 'main'", "update readme", "feat:missing space", "feat(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Update stuff")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_bump_level(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b", "chore!: c"]), MAJOR)
        self.assertEqual(bump_level(["fix: a", "feat(x): b"]), MINOR)
        self.assertEqual(bump_level(["docs: a", "fix: b"]), PATCH)
        self.assertIsNone(bump_level(["docs: a", "random commit"]))
        self.assertIsNone(bump_level([]))

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(next_version("v1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Merge pull request #1"]), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: new api"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0")

    def test_pre_1_0_feature_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(cli): flag"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat: first"]), "0.0.2")

    def test_pre_1_0_without_releasable_commits(self) -> None:
        self.assertEqual(next_version("0.4.2", ["chore: tidy"]), "0.4.2")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: x")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "abc", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs(readme): explain install",
        "fix(parser): handle tabs",
        "feat: add export command",
        "Merge branch 'main'",
        "feat(api)!: remove legacy endpoint",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(cli): add --json flag",
        "fix: typo in message",
    ]

    def test_grouped_output(self) -> None:
        expected = (
            "## 2.0.0 (2026-01-01)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **feat(api):** remove legacy endpoint\n"
            "- **fix:** crash on empty file\n"
            "  - empty files now raise\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json flag\n"
            "- add export command\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "- typo in message\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **docs(readme):** explain install\n"
            "- Merge branch 'main'\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS, date="2026-01-01"), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        self.assertEqual(render_release_notes("1.0.0", list(reversed(self.COMMITS))), forward)
        self.assertEqual(render_release_notes("1.0.0", self.COMMITS), forward)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: one"])
        self.assertEqual(notes, "## 0.1.1\n\n### Fixes\n\n- one\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
