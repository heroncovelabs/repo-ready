import unittest

from repo_ready.changelog_builder_d27n2_058 import (
    ConventionalCommit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support nested scopes\n\nBody text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested scopes")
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
            "Explain the change.\n"
            "\n"
            "BREAKING CHANGE: the `legacy` key is gone\n"
            "  and must be migrated.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the `legacy` key is gone and must be migrated."
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: y").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): \n",
            "Merge branch 'main' into dev\n\nBREAKING CHANGE: ignored",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("  Update README \nmore").subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertIsNone(bump_level(["docs: typo", "Update README"]))
        self.assertEqual(bump_level(["docs: typo", "fix: a"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: b", "chore!: c"]), "major")

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat: b", "fix!: c"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )
        self.assertEqual(next_version("1.2.3", ["chore: x", "Update"]), "1.2.3")

    def test_pre_1_0_versions(self) -> None:
        self.assertEqual(next_version("0.3.1", ["fix: a"]), "0.3.2")
        self.assertEqual(next_version("0.3.1", ["feat: a"]), "0.4.0")
        self.assertEqual(next_version("0.3.1", ["feat!: a"]), "0.4.0")
        self.assertEqual(
            next_version("0.0.5", ["fix: a\n\nBREAKING CHANGE: b"]), "0.1.0"
        )
        self.assertEqual(next_version("0.3.1", []), "0.3.1")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat: add --json flag",
        "feat(api)!: rename endpoints\n\nBREAKING CHANGE: clients must update URLs",
        "fix: crash on empty file",
        "feat(cli): colour output",
    ]

    EXPECTED = (
        "## 1.0.0 - 2026-12-27\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **api:** rename endpoints\n"
        "  - clients must update URLs\n"
        "\n"
        "### Features\n"
        "\n"
        "- **cli:** colour output\n"
        "- add --json flag\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **cli:** exit code on error\n"
        "- crash on empty file\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- **chore(deps):** bump lib\n"
        "- Update README\n"
    )

    def test_grouped_markdown(self) -> None:
        notes = render_release_notes("1.0.0", self.COMMITS, date="2026-12-27")
        self.assertEqual(notes, self.EXPECTED)

    def test_output_is_order_independent(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS, date="2026-12-27")
        backward = render_release_notes(
            "1.0.0", list(reversed(self.COMMITS)), date="2026-12-27"
        )
        self.assertEqual(forward, backward)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")
        self.assertEqual(render_release_notes("0.1.1", []), "## 0.1.1\n\nNo changes.\n")

    def test_build_release(self) -> None:
        release = build_release("0.9.0", self.COMMITS, date="2026-12-27")
        self.assertEqual(release["version"], "0.10.0")
        self.assertTrue(release["notes"].startswith("## 0.10.0 - 2026-12-27\n"))


if __name__ == "__main__":
    unittest.main()
