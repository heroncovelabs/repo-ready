import unittest

from repo_ready.changelog_builder_d24e1_174 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages: str) -> list[ConventionalCommit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertEqual(commit.header, "feat(parser): support arrays")

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: add thing").type, "feat")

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
            "BREAKING CHANGE: the `path` option was removed\n"
            "in favour of `paths`.\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the `path` option was removed in favour of `paths`.",
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y changed")

    def test_footer_token_in_body_text_is_not_breaking(self) -> None:
        commit = parse_commit("docs: explain\n\nSee the BREAKING CHANGE: section.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            "fix: ",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: nope")
        self.assertIsNone(commit.type)
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        cases = [
            (("fix: a",), "1.2.4"),
            (("perf: a",), "1.2.4"),
            (("feat: a", "fix: b"), "1.3.0"),
            (("fix: a", "feat!: b"), "2.0.0"),
            (("fix: a\n\nBREAKING CHANGE: b",), "2.0.0"),
            (("docs: a", "chore(deps): b", "Random commit"), "1.2.3"),
            ((), "1.2.3"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", _parse_all(*messages)), expected)

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        commits = _parse_all("feat(api)!: rename", "fix: b")
        self.assertEqual(bump_level(commits), "major")
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_pre_1_0_breaking_footer_bumps_minor(self) -> None:
        commits = _parse_all("fix: a\n\nBREAKING CHANGE: b")
        self.assertEqual(next_version("0.0.3", commits), "0.1.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", _parse_all("feat: a")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _parse_all("fix: a")), "0.4.3")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", _parse_all("feat: a")), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = (
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Tidy up whitespace",
        "feat: add export command",
        "feat(api)!: remove legacy route",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now error",
        "feat(api): add pagination",
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", _parse_all(*self.MESSAGES))
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- crash on empty file\n"
            "  - empty files now error\n"
            "- **api:** remove legacy route\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export command\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Tidy up whitespace\n"
            "- chore(deps): bump lib\n"
        )
        self.assertEqual(notes, expected)

    def test_independent_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", _parse_all(*self.MESSAGES))
        backward = render_release_notes("1.0.0", _parse_all(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
