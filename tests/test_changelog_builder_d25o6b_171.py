import unittest

from repo_ready.changelog_builder_d25o6b_171 import (
    ConventionalCommit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


def _commits(*messages: str) -> list[ConventionalCommit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Loads TOML instead of INI.\n"
            "\n"
            "BREAKING CHANGE: INI files are no longer read;\n"
            "  convert them to TOML.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "INI files are no longer read; convert them to TOML.",
        )
        self.assertIn("Loads TOML instead of INI.", commit.body)

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y changed")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Update README\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Update README")

    def test_malformed_headers_are_non_conventional(self) -> None:
        for message in ("feat:missing space", "feat(): empty scope", "feat: ", ""):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).conventional)


class TestNextVersion(unittest.TestCase):
    def test_breaking_bumps_major(self) -> None:
        commits = _commits("fix: a", "feat!: b")
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = _commits("fix: a\n\nBREAKING CHANGE: removed b")
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.4.2", _commits("feat(cli): a", "fix: b")), "1.5.0")

    def test_fix_and_perf_bump_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", _commits("fix: a")), "1.4.3")
        self.assertEqual(next_version("1.4.2", _commits("perf: a")), "1.4.3")

    def test_no_release_commits_keep_version(self) -> None:
        commits = _commits("docs: a", "chore(deps): b", "Merge branch 'x'")
        self.assertEqual(next_version("1.4.2", commits), "1.4.2")
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.7", _commits("feat!: a")), "0.4.0")
        commits = _commits("fix: a\n\nBREAKING CHANGE: b")
        self.assertEqual(next_version("0.3.7", commits), "0.4.0")

    def test_zero_x_feat_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.3.7", _commits("feat: a")), "0.3.8")
        self.assertEqual(next_version("0.3.7", _commits("fix: a")), "0.3.8")

    def test_zero_zero_x(self) -> None:
        self.assertEqual(next_version("0.0.1", _commits("feat!: a")), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore: tidy",
        "fix(parser): handle tabs",
        "feat(cli): add --json",
        "Update README",
        "feat(api)!: replace auth",
        "fix: off-by-one\n\nBREAKING CHANGE: indexes now start at 1",
        "feat: colour output",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", _commits(*self.MESSAGES))
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- indexes now start at 1\n"
            "- **api:** replace auth\n"
            "\n"
            "### Features\n"
            "\n"
            "- colour output\n"
            "- **api:** replace auth\n"
            "- **cli:** add --json\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- off-by-one\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- tidy\n"
        )
        self.assertEqual(notes, expected)

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("1.0.0", _commits(*self.MESSAGES))
        backward = render_release_notes("1.0.0", _commits(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _commits("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release(self) -> None:
        version, notes = build_release("0.9.0", ["feat(core): a", "docs: b"])
        self.assertEqual(version, "0.9.1")
        self.assertTrue(notes.startswith("## 0.9.1\n"))
        self.assertIn("- **core:** a", notes)


if __name__ == "__main__":
    unittest.main()
