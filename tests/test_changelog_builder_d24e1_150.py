import unittest

from repo_ready.changelog_builder_d24e1_150 import (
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
        commit = parse_commit("feat(parser): support scopes")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support scopes")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config format\n\nLonger body.\n\nBREAKING CHANGE: old keys are rejected"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "old keys are rejected")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tighten checks\n\nBREAKING-CHANGE: stricter")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "stricter")

    def test_footer_text_in_header_body_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain the BREAKING CHANGE: policy")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertEqual(commit.subject, "Merge branch 'main'")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:typo").conventional)

    def test_empty_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("   \n ")


class TestNextVersion(unittest.TestCase):
    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat!: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat(ui): b"]), "1.5.0")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix(core): a", "docs: b"]), "1.4.3")

    def test_no_release_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.4.2", ["chore: a", "Update README"]), "1.4.2")
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.4", ["feat!: b"]), "0.4.0")
        self.assertEqual(next_version("0.3.4", ["fix: a\n\nBREAKING CHANGE: b"]), "0.4.0")

    def test_pre_1_0_feat_and_fix(self) -> None:
        self.assertEqual(next_version("0.3.4", ["feat: b"]), "0.4.0")
        self.assertEqual(next_version("0.3.4", ["fix: b"]), "0.3.5")

    def test_zero_zero_breaking(self) -> None:
        self.assertEqual(next_version("0.0.1", ["feat(api)!: b"]), "0.1.0")

    def test_invalid_base_raises(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "docs(readme): clarify install",
        "fix(cli): exit code on error",
        "Update CONTRIBUTING",
        "feat: add export",
        "feat(api)!: rename endpoints",
        "fix: tolerate blanks\n\nBREAKING CHANGE: blank lines now kept",
        "feat(ui): dark mode",
    ]

    def test_grouped_sections_in_fixed_order(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** rename endpoints\n"
            "- tolerate blanks (blank lines now kept)\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **ui:** dark mode\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- docs: **readme:** clarify install\n"
            "- Update CONTRIBUTING\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_section_order_constant(self) -> None:
        self.assertEqual(SECTIONS, ("Breaking Changes", "Features", "Fixes", "Other Changes"))

    def test_deterministic(self) -> None:
        first = render_release_notes("2.0.0", self.MESSAGES)
        second = render_release_notes("2.0.0", iter(list(self.MESSAGES)))
        self.assertEqual(first, second)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
