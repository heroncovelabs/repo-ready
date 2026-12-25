import unittest

from repo_ready.changelog_builder_d25o5_083 import (
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


def parse_all(*messages: str):
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support nested lists\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested lists")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "A body mentioning a BREAKING CHANGE: mid-line is not a footer.\n"
            "\n"
            "Reviewed-by: Z\n"
            "BREAKING CHANGE: the `extends` key now\n"
            "  requires an absolute path\n"
            "Refs #123\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes,
            ("the `extends` key now requires an absolute path",),
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag --old")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("removed flag --old",))

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main' into dev",
            "update readme",
            "feat:missing space",
            "feat(scope: unbalanced",
            "fix: ",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("tweak things\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(parse_all("docs: x", "chore: y")), None)
        self.assertEqual(bump_level(parse_all("fix: a", "docs: b")), "patch")
        self.assertEqual(bump_level(parse_all("fix: a", "feat: b")), "minor")
        self.assertEqual(bump_level(parse_all("feat: a", "fix!: b")), "major")

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", parse_all("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", parse_all("perf: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", parse_all("fix: a", "feat: b")), "1.3.0")
        self.assertEqual(
            next_version("v1.2.3", parse_all("feat: a", "chore: b\n\nBREAKING CHANGE: c")),
            "2.0.0",
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", parse_all("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", parse_all("feat: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", parse_all("feat(api)!: a")), "0.5.0")
        self.assertEqual(
            next_version("0.0.1", parse_all("fix: a\n\nBREAKING CHANGE: b")), "0.1.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = parse_all("docs: a", "Merge pull request #1", "chore(ci): b")
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("0.3.0", []), "0.3.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = (
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "feat: add --json flag",
        "Merge branch 'main'",
        "feat(api)!: rename endpoint\n\nBREAKING CHANGE: /v1/items is now /v1/things",
        "fix: typo in help",
        "feat(api): pagination",
    )

    def test_grouped_ordered_output(self) -> None:
        notes = render_release_notes("2.0.0", parse_all(*self.COMMITS))
        self.assertEqual(
            notes,
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** rename endpoint\n"
            "  - /v1/items is now /v1/things\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **api:** pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- typo in help\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge branch 'main'\n"
            "- chore(deps): bump lib\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", parse_all(*self.COMMITS))
        backward = render_release_notes("1.0.0", parse_all(*reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", parse_all("fix: a"))
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
