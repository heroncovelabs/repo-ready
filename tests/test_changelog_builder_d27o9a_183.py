import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d27o9a_183 import (
    MAJOR,
    MINOR,
    PATCH,
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(type="fix", scope=None, subject="handle empty input"))

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support footers")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support footers")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_note, "")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the old INI format\n"
            "is no longer read\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the old INI format is no longer read")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: callers must pass y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "callers must pass y")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nThis mentions a BREAKING CHANGE: inline.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.type, "")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Merge branch 'main'")

    def test_malformed_headers_are_non_conventional(self) -> None:
        for message in ("feat:missing space", "feat(): empty scope", "feat: ", "", "1fix: digits"):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).conventional)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("fix: x").subject = "y"  # type: ignore[misc]


class TestVersioning(unittest.TestCase):
    def test_parse_version(self) -> None:
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_bump_level(self) -> None:
        self.assertIsNone(bump_level(["docs: readme", "chore: deps", "random message"]))
        self.assertEqual(bump_level(["docs: readme", "fix: bug"]), PATCH)
        self.assertEqual(bump_level(["fix: bug", "feat: thing"]), MINOR)
        self.assertEqual(bump_level(["feat: thing", "chore!: drop py3.8"]), MAJOR)
        self.assertEqual(bump_level(["fix: bug\n\nBREAKING CHANGE: api changed"]), MAJOR)

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat(api)!: a"]), "2.0.0")
        self.assertEqual(next_version("v1.2.3", ["docs: a", "WIP"]), "1.2.3")

    def test_pre_1_0_bumps_shift_down(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["chore: a"]), "0.4.2")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("2.0.0", ["Update README", "oops"]), "2.0.0")


class TestReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(ci): cache pip",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat(parser): scopes",
        "feat: add --json",
        "feat(api)!: rename endpoints",
        "fix: crash\n\nBREAKING CHANGE: config key renamed",
    ]

    def test_grouped_markdown(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-31")
        expected = (
            "## 2.0.0 (2026-01-31)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- crash: config key renamed\n"
            "- **api:** rename endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json\n"
            "- **parser:** scopes\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- **ci:** cache pip\n"
        )
        self.assertEqual(notes, expected)

    def test_output_is_independent_of_commit_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: one"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- one\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_accepts_parsed_commits(self) -> None:
        commits = [parse_commit("feat: a")]
        self.assertEqual(render_release_notes("1.1.0", commits), render_release_notes("1.1.0", ["feat: a"]))

    def test_build_release(self) -> None:
        version, notes = build_release("0.4.0", ["feat(core): a", "fix: b"])
        self.assertEqual(version, "0.4.1")
        self.assertTrue(notes.startswith("## 0.4.1\n"))
        self.assertIn("- **core:** a", notes)


if __name__ == "__main__":
    unittest.main()
