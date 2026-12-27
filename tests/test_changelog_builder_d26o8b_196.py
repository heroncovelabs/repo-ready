import unittest

from repo_ready.changelog_builder_d26o8b_196 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support nested scopes\n\nBody text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested scopes")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoints")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Explain the change.\n"
            "\n"
            "BREAKING CHANGE: the `env` key is gone,\n"
            "use `environment` instead.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note,
            "the `env` key is gone, use `environment` instead.",
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed y")

    def test_footer_token_must_be_uppercase(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): empty scope",
            "Merge branch 'main'\n\nBREAKING CHANGE: ignored",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.partition("\n")[0])


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat(core)!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertEqual(next_version("0.1.0", ["docs: a", "Update README"]), "0.1.0")

    def test_accepts_commit_objects_and_v_prefix(self) -> None:
        self.assertEqual(next_version("v2.0.0", [parse_commit("feat: a")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs(readme): clarify install",
        "fix(cli): exit code on error",
        "Update dependencies",
        "feat: add --json flag",
        "feat(api)!: rename endpoints\n\nBREAKING CHANGE: /v1 paths removed",
        "fix: off-by-one in pager",
        "chore!: drop Python 3.8",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- **api:** rename endpoints — /v1 paths removed\n"
            "- drop Python 3.8\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "- off-by-one in pager\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- docs: **readme:** clarify install\n"
            "- Update dependencies\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic(self) -> None:
        parsed = [parse_commit(message) for message in self.COMMITS]
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", parsed),
        )

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
