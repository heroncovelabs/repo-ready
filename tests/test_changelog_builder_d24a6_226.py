import unittest

from repo_ready.changelog_builder_d24a6_226 import (
    ConventionalCommit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit("fix", None, "handle empty input"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n\n"
            "Rewrites the loader.\n\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "Refs: #12"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config files must be TOML")
        self.assertEqual(commit.subject, "new config loader")

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_footer_text_in_header_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class NextVersionTests(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat!: break"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )
        self.assertEqual(next_version("0.4.1", ["feat: add"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.0.3", ["feat(api)!: break"]), "0.1.0")

    def test_no_release_worthy_commits(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("v1.2.3", []), "1.2.3")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class RenderReleaseNotesTests(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Merge branch 'main'",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "feat(api)!: remove legacy endpoint",
        "fix: crash\n\nBREAKING CHANGE: config key renamed",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-24")
        self.assertEqual(
            notes,
            "## 2.0.0 - 2026-12-24\n\n"
            "### Breaking Changes\n\n"
            "- **api:** remove legacy endpoint\n"
            "- crash (config key renamed)\n\n"
            "### Features\n\n"
            "- **parser:** support arrays\n"
            "- add --json flag\n\n"
            "### Bug Fixes\n\n"
            "- **cli:** exit code on error\n\n"
            "### Other Changes\n\n"
            "- Merge branch 'main'\n"
            "- bump deps\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS),
            render_release_notes("1.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )
        self.assertEqual(render_release_notes("1.0.1", []), "## 1.0.1\n\nNo changes.\n")


class BuildReleaseTests(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("0.9.0", ["feat: a", "docs: b"])
        self.assertEqual(release.version, "0.9.1")
        self.assertEqual(release.bump, "patch")
        self.assertTrue(release.notes.startswith("## 0.9.1\n"))

    def test_no_release(self) -> None:
        release = build_release("1.0.0", ["docs: b"])
        self.assertEqual(release.version, "1.0.0")
        self.assertIsNone(release.bump)


if __name__ == "__main__":
    unittest.main()
