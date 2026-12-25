import unittest

from repo_ready.changelog_builder_d25o4_183 import (
    ConventionalCommit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("feat: add login"),
            ConventionalCommit(type="feat", scope=None, subject="add login"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input\n\nLonger body.")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: the `extends` key\n"
            "is no longer supported\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `extends` key is no longer supported")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\r\n\r\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: nope").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main' into dev",
            "update readme",
            "feat:missing space",
            "feat(): empty scope",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_type_is_normalised_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n\n")


class NextVersionTests(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat: b", "chore!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(
            next_version("2.4.1", ["fix: a\n\nBREAKING CHANGE: gone"]), "3.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["docs: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.0.0", ["docs: a", "random"]), "1.0.0")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "abc"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class RenderReleaseNotesTests(unittest.TestCase):
    MESSAGES = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api)!: remove v1",
        "feat: add export",
        "fix: crash on start",
        "perf(db): faster query\n\nBREAKING CHANGE: index rebuilt on upgrade",
        "feat(auth): add sso",
    ]

    EXPECTED = (
        "## 2.0.0 - 2026-01-02\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **api:** remove v1\n"
        "- **db:** index rebuilt on upgrade\n"
        "\n"
        "### Features\n"
        "\n"
        "- add export\n"
        "- **auth:** add sso\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- crash on start\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- chore: bump deps\n"
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.MESSAGES, date="2026-01-02")
        self.assertEqual(notes, self.EXPECTED)

    def test_deterministic_regardless_of_input_order(self) -> None:
        reordered = list(reversed(self.MESSAGES))
        self.assertEqual(
            render_release_notes("2.0.0", reordered, date="2026-01-02"), self.EXPECTED
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")

    def test_build_release(self) -> None:
        version, notes = build_release("0.4.0", iter(["feat(ui): dark mode"]))
        self.assertEqual(version, "0.4.1")
        self.assertEqual(notes, "## 0.4.1\n\n### Features\n\n- **ui:** dark mode\n")


if __name__ == "__main__":
    unittest.main()
