import unittest

from repo_ready.changelog_builder_d25o2_171 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


def _commits(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_description, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n\n"
            "Loads YAML too.\n\n"
            "BREAKING CHANGE: the `cfg` key is now\n"
            "required in every file\n"
            "Refs: #42\n"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.subject, "new config loader")
        self.assertEqual(
            commit.breaking_description, "the `cfg` key is now required in every file"
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nThis mentions a BREAKING CHANGE: inline.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "feat:missing space", "fix(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Merge branch 'x'\n\nbody").subject, "Merge branch 'x'")


class TestNextVersion(unittest.TestCase):
    def test_major_minor_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", _commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _commits("perf: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _commits("fix: a", "feat: b")), "1.3.0")
        self.assertEqual(next_version("1.2.3", _commits("feat: b", "chore!: c")), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = _commits("fix: a\n\nBREAKING CHANGE: gone")
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_no_release_worthy_commits(self) -> None:
        commits = _commits("docs: a", "chore(ci): b", "Update README")
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_rules(self) -> None:
        self.assertEqual(next_version("0.4.1", _commits("feat!: a")), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", _commits("fix: a\n\nBREAKING CHANGE: b")), "0.5.0"
        )
        self.assertEqual(next_version("0.4.1", _commits("feat: a")), "0.5.0")
        self.assertEqual(next_version("0.4.1", _commits("fix: a")), "0.4.2")
        self.assertEqual(next_version("0.0.3", _commits("fix: a")), "0.0.4")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", _commits("fix: a")), "1.0.1")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = (
        "chore: bump deps",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "Update README",
        "feat: add --json flag\n\nBREAKING CHANGE: output format changed",
        "fix: typo",
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", _commits(*self.MESSAGES))
        self.assertEqual(
            notes,
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- output format changed\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- typo\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", _commits(*self.MESSAGES))
        backward = render_release_notes("1.0.0", _commits(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _commits("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release_on_0x(self) -> None:
        version, notes = build_release("0.9.0", ["feat(core)!: rename API", "docs: tweak"])
        self.assertEqual(version, "0.10.0")
        self.assertTrue(notes.startswith("## 0.10.0\n\n### Breaking Changes\n\n"))
        self.assertIn("- **core:** rename API\n", notes)
        self.assertIn("### Other Changes\n\n- tweak\n", notes)


if __name__ == "__main__":
    unittest.main()
