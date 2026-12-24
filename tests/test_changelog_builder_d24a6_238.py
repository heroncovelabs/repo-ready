import unittest

from repo_ready.changelog_builder_d24a6_238 import (
    SECTIONS,
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support nested scopes\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested scopes")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Explain the change.\n"
            "\n"
            "BREAKING CHANGE: the old format is no longer read\n"
            "  and must be migrated.\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.notes, ("the old format is no longer read and must be migrated.",))

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: env var renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.notes, ("env var renamed",))

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: mention BREAKING CHANGE: policy")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Merge branch 'main'", "fix:missing space", "feat(): empty scope", "WIP"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertIsNone(commit.type)
                self.assertEqual(commit.subject, message)

    def test_rejects_empty_and_non_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("   \n")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_bumps_after_1_0(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["perf: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: a", "fix!: b"], "2.0.0"),
            (["chore: a\n\nBREAKING CHANGE: b"], "2.0.0"),
            (["docs: a", "chore: b", "random commit"], "1.2.3"),
            ([], "1.2.3"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", messages), expected)

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rework"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_preserves_v_prefix(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["feat: a"]), "v1.1.0")

    def test_rejects_invalid_base(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest", None):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "fix(cli): exit code on error",
        "Update README",
        "feat: add export",
        "feat(api)!: remove legacy route",
        "chore: bump deps",
        "fix: off-by-one",
        "feat(cli): colour output",
        "docs: x\n\nBREAKING CHANGE: docs moved\nto a new site",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 1.0.0 (2026-12-24)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- x\n"
            "  - docs moved to a new site\n"
            "- **api:** remove legacy route\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **cli:** colour output\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- off-by-one\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n"
        )
        self.assertEqual(render_release_notes("1.0.0", self.MESSAGES, date="2026-12-24"), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.MESSAGES)
        backward = render_release_notes("1.0.0", list(reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_sections_order_and_empty_sections_omitted(self) -> None:
        self.assertEqual(SECTIONS, ("Breaking Changes", "Features", "Bug Fixes", "Other Changes"))
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
