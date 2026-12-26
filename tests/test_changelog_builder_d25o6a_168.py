import unittest

from repo_ready.changelog_builder_d25o6a_168 import (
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

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `path` option was removed\n"
            "in favour of `paths`.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the `path` option was removed in favour of `paths`."
        )
        self.assertIn("Rewrites the loader.", commit.body)

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y changed")

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "fix:missing space", "(scope): no type", ""):
            commit = parse_commit(message)
            self.assertFalse(commit.conventional, message)
            self.assertIsNone(commit.type)
            self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update things\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_pre_one_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b", "feat: c"]), "0.5.0"
        )
        self.assertEqual(bump_level("0.4.2", ["feat!: a"]), "minor")

    def test_no_releasable_commits(self) -> None:
        messages = ["docs: readme", "Merge branch 'main'", "chore(deps): bump"]
        self.assertIsNone(bump_level("1.0.0", messages))
        self.assertEqual(next_version("1.0.0", messages), "1.0.0")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_v_prefix_preserved(self) -> None:
        self.assertEqual(next_version("v2.0.0", ["feat: a"]), "v2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "docs: update guide",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "Tweak whitespace",
        "feat: add --json flag",
        "fix: handle empty input",
        "feat(api)!: remove legacy route",
        "refactor: tidy\n\nBREAKING CHANGE: config moved to TOML",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("1.0.0", self.MESSAGES, date="2026-12-26")
        expected = (
            "## 1.0.0 (2026-12-26)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- config moved to TOML\n"
            "- **api:** remove legacy route\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- handle empty input\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Tweak whitespace\n"
            "- docs: update guide\n"
        )
        self.assertEqual(notes, expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.MESSAGES)
        backward = render_release_notes("1.0.0", list(reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
