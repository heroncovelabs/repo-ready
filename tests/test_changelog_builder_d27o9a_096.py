import unittest

from repo_ready.changelog_builder_d27o9a_096 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support scopes\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support scopes")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: the `legacy` key is no longer read\n"
            "and must be migrated.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note,
            "the `legacy` key is no longer read and must be migrated.",
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            "Merge branch 'main' into dev",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: b"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat(api)!: b"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )

    def test_no_release_worthy_commits(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["docs: typo", "Update README"]), "1.2.3"
        )
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_accepts_v_prefix_and_parsed_commits(self) -> None:
        self.assertEqual(next_version("v2.0.0", [parse_commit("feat: x")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "abc"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs: update guide",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): support scopes",
        "feat: add --json flag",
        "fix: off-by-one",
        "feat(api)!: drop v1 endpoints",
        "refactor: tidy\n\nBREAKING CHANGE: `load()` now returns a dict",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### ⚠ BREAKING CHANGES\n"
            "\n"
            "- `load()` now returns a dict\n"
            "- **api:** drop v1 endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support scopes\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- off-by-one\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- docs: update guide\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a", ""])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )

    def test_accepts_commit_objects(self) -> None:
        commit = Commit(header="feat: x", subject="x", type="feat")
        self.assertIn("### Features\n\n- x\n", render_release_notes("1.1.0", [commit]))


if __name__ == "__main__":
    unittest.main()
