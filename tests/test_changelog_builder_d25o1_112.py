import unittest

from repo_ready.changelog_builder_d25o1_112 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat(ui): add button").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "and YAML is no longer read.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "config files must be TOML and YAML is no longer read.",
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_lowercase_breaking_footer_is_ignored(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): empty scope",
            "Merge branch 'main'\n\nBREAKING CHANGE: ignored",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("  Update README\nmore").subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (("fix: a",), "1.2.4"),
            (("perf: a",), "1.2.4"),
            (("fix: a", "feat: b"), "1.3.0"),
            (("feat: b", "fix!: c"), "2.0.0"),
            (("chore: x\n\nBREAKING CHANGE: gone",), "2.0.0"),
            (("docs: a", "Update README"), "1.2.3"),
            ((), "1.2.3"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", _parse_all(*messages)), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (("fix: a",), "0.4.2"),
            (("feat: b",), "0.5.0"),
            (("feat!: c",), "0.5.0"),
            (("fix: a\n\nBREAKING CHANGE: removed",), "0.5.0"),
            (("chore: a",), "0.4.1"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("0.4.1", _parse_all(*messages)), expected)

    def test_zero_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.3", _parse_all("feat!: x")), "0.1.0")

    def test_leading_v_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", _parse_all("feat: x")), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = (
        "docs(readme): clarify install",
        "fix(cli): exit code on error",
        "Update CI config",
        "feat(parser): support arrays",
        "feat(api)!: rename endpoints",
        "fix: off-by-one\n\nBREAKING CHANGE: index now starts at 1",
        "feat: add dark mode",
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", _parse_all(*self.COMMITS))
        self.assertEqual(
            notes,
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- index now starts at 1\n"
            "- **api:** rename endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- add dark mode\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update CI config\n"
            "- **readme:** docs: clarify install\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("2.0.0", _parse_all(*self.COMMITS))
        backward = render_release_notes("2.0.0", _parse_all(*reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
