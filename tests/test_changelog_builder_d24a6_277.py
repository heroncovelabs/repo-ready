import unittest

from repo_ready.changelog_builder_d24a6_277 import (
    Commit,
    bump_level,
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

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "Reviewed-by: Alice\n"
            "BREAKING CHANGE: the `extends` key\n"
            "  is no longer supported\n"
            "Refs #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes, ("the `extends` key is no longer supported",)
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y removed")
        self.assertEqual(commit.breaking_notes, ("y removed",))

    def test_footer_must_be_uppercase(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "feat:missing space", "feat: ", "(scope): no type", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def test_bump_level(self) -> None:
        self.assertIsNone(bump_level(_parse_all("chore: deps", "Merge branch")))
        self.assertEqual(bump_level(_parse_all("fix: a", "docs: b")), "patch")
        self.assertEqual(bump_level(_parse_all("fix: a", "feat: b")), "minor")
        self.assertEqual(bump_level(_parse_all("feat: a", "chore!: b")), "major")

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", _parse_all("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _parse_all("fix: a", "feat: b")), "1.3.0")
        self.assertEqual(
            next_version("v1.2.3", _parse_all("feat: a", "fix: b\n\nBREAKING CHANGE: c")),
            "2.0.0",
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", _parse_all("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", _parse_all("feat: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", _parse_all("feat(api)!: a")), "0.5.0")
        self.assertEqual(
            next_version("0.0.1", _parse_all("chore: x\n\nBREAKING CHANGE: y")), "0.1.0"
        )

    def test_no_release_returns_base(self) -> None:
        self.assertEqual(next_version("v2.0.0", _parse_all("docs: a", "WIP")), "2.0.0")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = (
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api)!: remove legacy endpoint",
        "feat: add --json flag",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", _parse_all(*self.COMMITS), date="2026-12-24")
        expected = (
            "## 2.0.0 (2026-12-24)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- empty files now raise\n"
            "- **api:** remove legacy endpoint\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **api:** remove legacy endpoint\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n"
        )
        self.assertEqual(notes, expected)

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("1.0.0", _parse_all(*self.COMMITS))
        backward = render_release_notes("1.0.0", _parse_all(*reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("0.1.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
