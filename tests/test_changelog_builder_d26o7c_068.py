import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d26o7c_068 import (
    SECTIONS,
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "refactor: rename config keys\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: `timeout` is now `timeout_s`\n"
            "and is measured in seconds.\n"
            "Reviewed-by: Sam\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes,
            ("`timeout` is now `timeout_s` and is measured in seconds.",),
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("y",))

    def test_breaking_text_in_header_or_prose_is_not_a_footer(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)
        self.assertFalse(parse_commit("docs: x\n\nmentions BREAKING CHANGE: inline").breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertEqual(commit, Commit(type=None, scope=None, subject="Merge branch 'main'"))
        self.assertFalse(commit.conventional)

    def test_malformed_headers_are_non_conventional(self) -> None:
        for header in ("feat:missing space", "feat(): empty scope", "feat: ", "fix(a)(b): x"):
            with self.subTest(header=header):
                self.assertIsNone(parse_commit(header).type)

    def test_invalid_messages(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)
        with self.assertRaises(ValueError):
            parse_commit("  \n ")

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("fix: x").subject = "y"


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "chore!: c"], "2.0.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "2.0.0"),
            (["docs: a", "chore(ci): b", "random message"], "1.2.3"),
            ([], "1.2.3"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("1.2.3", commits), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.2"),
            (["feat: b"], "0.4.2"),
            (["feat(api)!: c"], "0.5.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "0.5.0"),
            (["docs: a"], "0.4.1"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("0.4.1", commits), expected)

    def test_from_zero(self) -> None:
        self.assertEqual(next_version("0.0.0", ["feat: first"]), "0.0.1")
        self.assertEqual(next_version("0.0.3", ["feat!: reshape"]), "0.1.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: x"), "fix: y"]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "1.2.3-rc.1", "01.2.3", "", None):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api)!: remove legacy routes",
        "feat: add --json flag",
        "fix: off-by-one in pager",
        "perf(db): faster queries\n\nBREAKING CHANGE: requires Postgres 15",
        "feat(api): pagination",
    ]

    EXPECTED = (
        "## 2.0.0\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **api:** remove legacy routes\n"
        "- **db:** faster queries (requires Postgres 15)\n"
        "\n"
        "### Features\n"
        "\n"
        "- add --json flag\n"
        "- **api:** pagination\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- off-by-one in pager\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- bump deps\n"
    )

    def test_grouped_markdown(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), self.EXPECTED)

    def test_section_order(self) -> None:
        self.assertEqual(SECTIONS, ("Breaking Changes", "Features", "Bug Fixes", "Other Changes"))

    def test_deterministic_regardless_of_input_order(self) -> None:
        reordered = list(reversed(self.COMMITS))
        self.assertEqual(render_release_notes("2.0.0", reordered), self.EXPECTED)

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix(io): flush on close"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- **io:** flush on close\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n")


if __name__ == "__main__":
    unittest.main()
