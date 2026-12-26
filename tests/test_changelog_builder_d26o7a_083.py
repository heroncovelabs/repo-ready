import unittest

from repo_ready.changelog_builder_d26o7a_083 import (
    MAJOR,
    MINOR,
    PATCH,
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(parse_commit("fix: handle empty input"), Commit("fix", None, "handle empty input"))

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual((commit.type, commit.scope, commit.subject), ("feat", "parser", "support arrays"))
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertEqual((commit.type, commit.scope), ("refactor", "api"))
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config loader\n\nLonger body.\n\nBREAKING CHANGE: config.yml is no longer read\n"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config.yml is no longer read")
        self.assertEqual(commit.subject, "new config loader")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_footer_in_header_is_not_a_footer(self) -> None:
        commit = parse_commit("BREAKING CHANGE: everything")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main' into dev\n\nBREAKING CHANGE: ignored")
        self.assertEqual(commit, Commit(None, None, "Merge branch 'main' into dev"))
        self.assertFalse(commit.conventional)

    def test_malformed_headers_are_non_conventional(self) -> None:
        for message in ("feat:missing space", "feat(): empty scope", "(scope): no type", "feat:  "):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message).type)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertIsNone(bump_level(["docs: readme", "chore: tidy", "random text"]))
        self.assertEqual(bump_level(["fix: a", "docs: b"]), PATCH)
        self.assertEqual(bump_level(["fix: a", "feat: b"]), MINOR)
        self.assertEqual(bump_level(["feat: a", "chore!: b"]), MAJOR)

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b\n\nBREAKING CHANGE: c"]), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(core)!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["docs: x\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_no_bump_returns_base(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["docs: a", "WIP"]), "v1.0.0")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_v_prefix_preserved(self) -> None:
        self.assertEqual(next_version("v2.9.9", ["feat: a"]), "v2.10.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a"), "fix: b"]), "1.1.0")

    def test_invalid_base_rejected(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "version"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "Update README",
        "feat: dark mode\n\nBREAKING CHANGE: theme option renamed",
        "fix: off-by-one",
        "feat(api)!: remove legacy routes",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- dark mode (theme option renamed)\n"
            "- **api:** remove legacy routes\n"
            "\n"
            "### Features\n"
            "\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- off-by-one\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS, date="2026-01-02"), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        self.assertEqual(forward, render_release_notes("1.0.0", list(reversed(self.COMMITS))))
        self.assertTrue(forward.startswith("## 1.0.0\n"))

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
