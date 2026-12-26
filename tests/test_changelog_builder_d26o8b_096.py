import unittest

from repo_ready.changelog_builder_d26o8b_096 import (
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased_and_empty_scope_is_none(self) -> None:
        commit = parse_commit("Feat(): add thing")
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now a list\n"
            "  instead of a string.\n"
            "Refs: #42\n"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now a list instead of a string.")

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tighten validation\n\nBREAKING-CHANGE: rejects unknown keys")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "rejects unknown keys")

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a real footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Merge branch 'main' into dev", "fix:missing space", "Update README\n\nBody"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertEqual(commit.subject, message.splitlines()[0])

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update things\n\nBREAKING CHANGE: everything")
        self.assertFalse(commit.breaking)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class NextVersionTests(unittest.TestCase):
    def test_bump_levels(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["perf: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "fix(x)!: c"], "2.0.0"),
            (["docs: a\n\nBREAKING CHANGE: removed docs"], "2.0.0"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", _parse_all(*messages)), expected)

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = _parse_all("docs: typo", "chore: deps", "Random commit")
        self.assertIsNone(bump_level(commits))
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_zero_major_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", _parse_all("feat!: new api")), "0.5.0")
        footer = _parse_all("fix: x\n\nBREAKING CHANGE: y")
        self.assertEqual(next_version("0.4.2", footer), "0.5.0")

    def test_zero_major_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", _parse_all("feat: a")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _parse_all("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.0.1", _parse_all("fix: a")), "0.0.2")

    def test_v_prefix_accepted_and_dropped(self) -> None:
        self.assertEqual(next_version("v1.0.0", _parse_all("feat: a")), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class RenderReleaseNotesTests(unittest.TestCase):
    def test_grouped_and_ordered_sections(self) -> None:
        commits = _parse_all(
            "chore(deps): bump lib",
            "fix(cli): exit code on error",
            "Tidy up whitespace",
            "feat: add --json flag",
            "feat(api)!: rename endpoints",
            "fix: wrong default\n\nBREAKING CHANGE: default port is now 8080",
            "feat(cli): colour output",
            "docs: clarify usage",
        )
        expected = (
            "## 1.0.0 (2026-12-26)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** rename endpoints\n"
            "- default port is now 8080\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **cli:** colour output\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **chore(deps):** bump lib\n"
            "- Tidy up whitespace\n"
            "- **docs:** clarify usage\n"
        )
        self.assertEqual(render_release_notes("1.0.0", commits, date="2026-12-26"), expected)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\nNo notable changes.\n")

    def test_deterministic_output(self) -> None:
        messages = ("feat(a): x", "fix(b): y", "Other")
        first = render_release_notes("2.0.0", _parse_all(*messages))
        second = render_release_notes("2.0.0", _parse_all(*messages))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
