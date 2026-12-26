import unittest

from repo_ready.changelog_builder_d26o8b_120 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(type="fix", scope=None, subject="handle empty input", breaking=False),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(cli): add --verbose flag\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --verbose flag")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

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
            "Rewrites the loader.\n"
            "\n"
            "Refs: #12\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "  instead of INI.\n"
            "Reviewed-by: Alice\n"
            "BREAKING-CHANGE: the --ini flag was removed\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes,
            (
                "config files must be TOML instead of INI.",
                "the --ini flag was removed",
            ),
        )

    def test_empty_breaking_footer_still_breaking(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING CHANGE:")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "fix:missing space",
            "feat(): empty scope",
            "WIP\n\nBREAKING CHANGE: ignored without a conventional header",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0])

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "fix(x)!: c"], "2.0.0"),
            (["docs: d", "chore: e"], "1.2.3"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "2.0.0"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", messages), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.2"),
            (["feat: b"], "0.4.2"),
            (["feat!: c"], "0.5.0"),
            (["chore: x\n\nBREAKING CHANGE: removed"], "0.5.0"),
            (["style: s"], "0.4.1"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("0.4.1", messages), expected)

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["Update README", "oops"]), "1.0.0")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "docs: update guide",
        "fix(parser): handle tabs",
        "Update README",
        "feat(cli): add --json",
        "feat!: drop Python 3.8",
        "feat: add plugin hooks",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "chore(deps): bump lib",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### ⚠ BREAKING CHANGES\n"
            "\n"
            "- drop Python 3.8\n"
            "- empty files now raise\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json\n"
            "- add plugin hooks\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **chore(deps):** bump lib\n"
            "- **docs:** update guide\n"
            "- Update README\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("2.0.0", self.MESSAGES)
        backward = render_release_notes("2.0.0", list(reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix(io): close handles"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- **io:** close handles\n")
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_build_release(self) -> None:
        version, notes = build_release("0.9.0", iter(["feat(ui)!: new layout"]))
        self.assertEqual(version, "0.10.0")
        self.assertEqual(notes, "## 0.10.0\n\n### ⚠ BREAKING CHANGES\n\n- **ui:** new layout\n")


if __name__ == "__main__":
    unittest.main()
