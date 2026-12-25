import unittest

from repo_ready.changelog_builder_d24e1_277 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit("fix", None, "handle empty input", False),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertIsNotNone(commit)
        assert commit is not None
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        commit = parse_commit("Feat: shout")
        assert commit is not None
        self.assertEqual(commit.type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Reworks loading.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "  instead of INI.\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes, ("config files must be TOML instead of INI.",)
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("removed flag",))

    def test_footer_in_header_line_is_not_breaking(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: usage")
        assert commit is not None
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): empty scope",
            "feat( ): blank scope",
            "fix: ",
            "",
            "   \n",
            "Merge branch 'main' into dev",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        message = "fix: a\n\nBREAKING CHANGE: behaviour changed"
        self.assertEqual(next_version("1.2.3", [message]), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: b"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: c"]), "0.5.0")
        self.assertEqual(
            next_version("0.0.1", ["chore: x\n\nBREAKING CHANGE: y"]), "0.1.0"
        )

    def test_no_release_worthy_commits(self) -> None:
        commits = ["docs: typo", "chore(ci): bump", "Update README"]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_leading_v_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["feat: a"]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: tidy",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "fix: crash on empty file",
        "feat(api)!: remove v1",
        "refactor: loader\n\nBREAKING CHANGE: load() is now async",
    ]

    EXPECTED = (
        "## 2.0.0\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- load() is now async\n"
        "- **api:** remove v1\n"
        "\n"
        "### Features\n"
        "\n"
        "- add --json flag\n"
        "- **parser:** support arrays\n"
        "\n"
        "### Fixes\n"
        "\n"
        "- crash on empty file\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- tidy\n"
    )

    def test_grouped_and_ordered(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), self.EXPECTED)

    def test_deterministic_regardless_of_input_order(self) -> None:
        reversed_notes = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(reversed_notes, self.EXPECTED)

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## 0.1.1\n\n### Fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
