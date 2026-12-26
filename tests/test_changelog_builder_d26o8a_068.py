import unittest

from repo_ready.changelog_builder_d26o8a_068 import (
    MAJOR,
    MINOR,
    PATCH,
    ConventionalCommit,
    Release,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config format\n\nLonger body.\n\nBREAKING CHANGE: config.yml is no longer read\nuse config.toml instead"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.subject, "new config format")
        self.assertEqual(commit.breaking_note, "config.yml is no longer read use config.toml instead")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tighten validation\n\nBREAKING-CHANGE: rejects blank names")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "rejects blank names")

    def test_footer_text_in_header_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: footers").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "fix missing colon", "feat:no space", "feat(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("  Merge branch 'main'\n\nbody").subject, "Merge branch 'main'")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestVersioning(unittest.TestCase):
    def test_parse_version(self) -> None:
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_bump_level(self) -> None:
        self.assertEqual(bump_level(["fix: a", "chore: b"]), PATCH)
        self.assertEqual(bump_level(["fix: a", "feat: b"]), MINOR)
        self.assertEqual(bump_level(["feat: a", "chore!: b"]), MAJOR)
        self.assertIsNone(bump_level(["docs: a", "Random message"]))
        self.assertIsNone(bump_level([]))

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat: b\n\nBREAKING CHANGE: gone"]), "2.0.0")

    def test_no_release_keeps_base(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["docs: typo", "Update README"]), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api)!: remove legacy route",
        "feat: add export",
        "fix: crash on empty file",
        "feat(core): new engine\n\nBREAKING CHANGE: plugins must be rebuilt",
        "feat(api): pagination",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy route\n"
            "- **core:** new engine (plugins must be rebuilt)\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- chore: **deps:** bump lib\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS),
            render_release_notes("1.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("0.4.0", ["feat(cli): add flag", "fix: typo"])
        self.assertEqual(release.version, "0.5.0")
        self.assertEqual(release.notes, render_release_notes("0.5.0", ["feat(cli): add flag", "fix: typo"]))
        self.assertIsInstance(release, Release)

    def test_accepts_generator(self) -> None:
        release = build_release("1.0.0", (m for m in ["fix: a"]))
        self.assertEqual(release.version, "1.0.1")
        self.assertIn("- a", release.notes)


if __name__ == "__main__":
    unittest.main()
