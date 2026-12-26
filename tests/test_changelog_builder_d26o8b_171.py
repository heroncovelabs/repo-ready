import unittest

from repo_ready.changelog_builder_d26o8b_171 import (
    Commit,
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
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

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
            "BREAKING CHANGE: config files must now be YAML\n"
            "  instead of INI.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "config files must now be YAML instead of INI."
        )
        self.assertIn("Rewrites the loader.", commit.body)

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_breaking_footer_must_be_uppercase(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Merge branch 'main'", "update readme", "feat:no space", "fix(): x"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Big rewrite\n\nBREAKING CHANGE: everything")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_empty_message(self) -> None:
        self.assertEqual(parse_commit("  \n"), Commit(subject=""))


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "chore: b", "wip"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_rules(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["chore: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_v_prefix_preserved(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["feat: a"]), "v1.1.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat(parser): support arrays",
        "feat!: drop python 3.8",
        "fix: typo in help\n\nBREAKING CHANGE: --verbose flag removed",
        "feat(cli): add --json flag",
    ]

    EXPECTED = (
        "## 2.0.0 (2026-01-02)\n"
        "\n"
        "### BREAKING CHANGES\n"
        "\n"
        "- --verbose flag removed\n"
        "- drop python 3.8\n"
        "\n"
        "### Features\n"
        "\n"
        "- drop python 3.8\n"
        "- **cli:** add --json flag\n"
        "- **parser:** support arrays\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- typo in help\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- bump deps\n"
        "- Merge pull request #7\n"
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-02")
        self.assertEqual(notes, self.EXPECTED)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS, date="2026-01-02")
        backward = render_release_notes("2.0.0", reversed(self.COMMITS), date="2026-01-02")
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix(io): close file"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- **io:** close file\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n")


if __name__ == "__main__":
    unittest.main()
