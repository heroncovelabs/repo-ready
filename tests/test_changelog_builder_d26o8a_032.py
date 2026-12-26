import unittest

from repo_ready.changelog_builder_d26o8a_032 import (
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertEqual(commit.body, "Longer body.")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.header, "refactor(api)!: drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config format\n\n"
            "Explain the change.\n\n"
            "BREAKING CHANGE: the `extends` key is\n"
            "no longer supported\n"
            "Refs: #42"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the `extends` key is no longer supported",
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: y").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "feat:missing space",
            "feat(): \n",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        self.assertFalse(parse_commit("Tweak\n\nBREAKING CHANGE: no").breaking)


class NextVersionTests(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["docs: x", "chore: y"]), None)
        self.assertEqual(bump_level(["docs: x", "fix: y"]), "patch")
        self.assertEqual(bump_level(["fix: y", "feat: z"]), "minor")
        self.assertEqual(bump_level(["feat: z", "chore!: w"]), "major")

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: a\n\nBREAKING CHANGE: b"]), "2.0.0"
        )

    def test_no_release_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Random"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.3.1", ["feat!: a"]), "0.4.0")
        self.assertEqual(
            next_version("0.3.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.4.0"
        )
        self.assertEqual(next_version("0.3.1", ["feat: a"]), "0.4.0")
        self.assertEqual(next_version("0.3.1", ["fix: a"]), "0.3.2")
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


COMMITS = [
    "chore(deps): bump lodash",
    "fix(cli): exit code on error",
    "feat: add --json flag",
    "Update README",
    "fix: typo in help",
    "feat(api)!: remove legacy endpoint",
    "feat(config): new loader\n\nBREAKING CHANGE: YAML only",
    "feat(api): pagination",
]

EXPECTED_NOTES = """## 1.0.0 - 2026-12-26

### Breaking Changes

- **api:** remove legacy endpoint
- **config:** new loader — YAML only

### Features

- **api:** pagination
- add --json flag

### Bug Fixes

- **cli:** exit code on error
- typo in help

### Other Changes

- Update README
- chore(deps): bump lodash
"""


class RenderReleaseNotesTests(unittest.TestCase):
    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("1.0.0", COMMITS, date="2026-12-26")
        self.assertEqual(notes, EXPECTED_NOTES)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", list(reversed(COMMITS)), "2026-12-26"),
            EXPECTED_NOTES,
        )

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a", ""])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )


class BuildReleaseTests(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("0.9.0", COMMITS, date="2026-12-26")
        self.assertEqual(release.version, "0.10.0")
        self.assertEqual(release.bump, "major")
        self.assertTrue(release.notes.startswith("## 0.10.0 - 2026-12-26\n"))
        self.assertEqual(
            release.notes.split("\n", 1)[1], EXPECTED_NOTES.split("\n", 1)[1]
        )


if __name__ == "__main__":
    unittest.main()
