import unittest

from repo_ready.changelog_builder_d24e1_177 import (
    ParsedCommit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ParsedCommit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support unicode\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support unicode")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "  instead of INI.\n"
            "Refs: #42\n"
            "BREAKING-CHANGE: env vars renamed"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes,
            ("config files must be TOML instead of INI.", "env vars renamed"),
        )

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README\n\nBREAKING CHANGE: nope", "feat:missing space", "feat: "):
            commit = parse_commit(message)
            self.assertFalse(commit.conventional)
            self.assertIsNone(commit.scope)
            self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nmore").subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertIsNone(bump_level(["docs: typo", "Merge branch main"]))
        self.assertEqual(bump_level(["fix: a", "docs: b"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat(x): b"]), "minor")
        self.assertEqual(bump_level(["feat: a", "chore: b\n\nBREAKING CHANGE: c"]), "major")

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["chore: a", "WIP"]), "1.2.3")

    def test_pre_1_0_versions(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat(api)!: a"]), "0.1.0")
        self.assertEqual(next_version("0.4.2", ["docs: a"]), "0.4.2")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1"):
            with self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat(parser): add streaming mode",
        "feat: add --json flag",
        "docs(readme): fix typo",
        "refactor(core)!: rename Engine\n\nBREAKING CHANGE: Engine is now Runner",
        "fix: crash on empty file",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **core:** rename Engine\n"
            "  - Engine is now Runner\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** add streaming mode\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- chore: bump deps\n"
            "- docs(readme): fix typo\n"
            "- Merge pull request #7\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        self.assertEqual(render_release_notes("1.0.0", list(reversed(self.COMMITS))), forward)

    def test_omits_empty_sections(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")
        self.assertEqual(render_release_notes("1.0.1", []), "## 1.0.1\n\n_No changes._\n")

    def test_build_release(self) -> None:
        version, notes = build_release("0.3.0", self.COMMITS)
        self.assertEqual(version, "0.4.0")
        self.assertTrue(notes.startswith("## 0.4.0\n\n### Breaking Changes\n"))


if __name__ == "__main__":
    unittest.main()
