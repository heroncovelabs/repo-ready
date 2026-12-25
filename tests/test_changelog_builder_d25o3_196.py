import unittest

from repo_ready.changelog_builder_d25o3_196 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_lowercased(self) -> None:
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
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `extends` key\n"
            "  is no longer supported\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes, ("the `extends` key is no longer supported",)
        )
        self.assertIn("Rewrites the loader.", commit.body)

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("y changed",))

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: nope")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): empty scope",
            "feat: ",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nmore").subject, "Update README")

    def test_footer_on_non_conventional_commit_is_ignored(self) -> None:
        commit = parse_commit("Big change\n\nBREAKING CHANGE: something")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["feat!: x", "fix: y"]), "major")
        self.assertEqual(bump_level(["feat: x", "fix: y"]), "minor")
        self.assertEqual(bump_level(["perf: x", "docs: y"]), "patch")
        self.assertIsNone(bump_level(["docs: x", "Merge branch main"]))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(
            next_version("1.2.3", ["feat: b", "chore: c\n\nBREAKING CHANGE: d"]),
            "2.0.0",
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "WIP"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: remove"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: a")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(parser): handle tabs",
        "Merge pull request #7",
        "feat: add export",
        "feat(cli)!: rename flag\n\nBREAKING CHANGE: use --out instead of -o",
        "fix: off-by-one",
        "feat(api): add search",
    ]

    def test_grouped_output(self) -> None:
        expected = (
            "## 1.0.0 (2026-12-25)\n"
            "\n"
            "### ⚠ BREAKING CHANGES\n"
            "\n"
            "- **cli:** rename flag\n"
            "  - use --out instead of -o\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** add search\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- off-by-one\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- bump deps\n"
        )
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS, date="2026-12-25"), expected
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a", ""])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n")

    def test_accepts_parsed_commits(self) -> None:
        commit = ConventionalCommit(type="docs", scope="readme", subject="typo")
        self.assertIn("- **readme:** typo", render_release_notes("1.0.1", [commit]))


if __name__ == "__main__":
    unittest.main()
