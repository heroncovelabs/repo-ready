import unittest

from repo_ready.changelog_builder_d27o10c_218 import (
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_and_subject(self) -> None:
        commit = parse_commit("feat: add export")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add export")
        self.assertFalse(commit.is_breaking)

    def test_scope_is_parsed(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")

    def test_empty_scope_is_not_a_scope(self) -> None:
        commit = parse_commit("fix(): tidy")
        self.assertFalse(commit.conventional)

    def test_bang_marks_breaking_without_footer(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertTrue(commit.is_breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer_is_captured(self) -> None:
        message = (
            "feat(core): new config format\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: config files must be migrated\n"
            "with the migrate tool."
        )
        commit = parse_commit(message)
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.is_breaking)
        self.assertEqual(
            commit.breaking_notes,
            ("config files must be migrated with the migrate tool.",),
        )
        self.assertEqual(commit.body, "Body paragraph.")

    def test_breaking_hyphen_footer_is_captured(self) -> None:
        commit = parse_commit("fix: rework\n\nBREAKING-CHANGE: exit codes changed")
        self.assertTrue(commit.is_breaking)
        self.assertEqual(commit.breaking_notes, ("exit codes changed",))

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: rework\n\nbreaking change: maybe")
        self.assertFalse(commit.is_breaking)

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the README\n\nMore detail here.")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the README")
        self.assertFalse(commit.is_breaking)

    def test_non_conventional_breaking_footer_is_ignored(self) -> None:
        commit = parse_commit("misc change\n\nBREAKING CHANGE: something")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.is_breaking)

    def test_type_is_normalised_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: Shout").type, "feat")


class TestParseVersion(unittest.TestCase):
    def test_parses_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_malformed(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "a.b.c", "01.2.3"):
            with self.subTest(version=bad):
                with self.assertRaises(ValueError):
                    parse_version(bad)


class TestBumpAndNextVersion(unittest.TestCase):
    def test_breaking_footer_bumps_major_after_1_0(self) -> None:
        msgs = ["fix: small", "feat: other\n\nBREAKING CHANGE: removed flag"]
        self.assertEqual(bump_level(msgs), "major")
        self.assertEqual(next_version("1.4.2", msgs), "2.0.0")

    def test_bang_bumps_major_after_1_0(self) -> None:
        self.assertEqual(next_version("1.4.2", ["refactor(api)!: rename"]), "2.0.0")

    def test_feature_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat(cli): add flag"]), "1.5.0")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: crash"]), "1.4.3")
        self.assertEqual(next_version("1.4.2", ["perf: faster"]), "1.4.3")

    def test_no_release_worthy_commits_keeps_base(self) -> None:
        msgs = ["docs: readme", "chore: deps", "random message"]
        self.assertIsNone(bump_level(msgs))
        self.assertEqual(next_version("1.4.2", msgs), "1.4.2")

    def test_non_conventional_commits_never_bump(self) -> None:
        self.assertEqual(next_version("1.4.2", ["Add feature X", "fixed bug"]), "1.4.2")
        self.assertEqual(
            next_version("1.4.2", ["oops\n\nBREAKING CHANGE: nope"]), "1.4.2"
        )

    def test_order_independent(self) -> None:
        msgs = ["fix: a", "feat: b", "feat!: c"]
        self.assertEqual(next_version("2.0.0", msgs), next_version("2.0.0", reversed(msgs)))
        self.assertEqual(next_version("2.0.0", msgs), "3.0.0")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat!: rewrite"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.7", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat(ui): new view"]), "0.4.8")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.7", ["fix: typo"]), "0.4.8")

    def test_zero_x_breaking_outranks_feature(self) -> None:
        msgs = ["feat: a", "feat!: b"]
        self.assertEqual(next_version("0.4.7", msgs), "0.5.0")

    def test_zero_x_no_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("0.4.7", ["docs: x"]), "0.4.7")

    def test_v_prefixed_base_returns_plain_version(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_ordered_breaking_features_fixes_other(self) -> None:
        msgs = [
            "docs: readme",
            "fix: crash",
            "feat: export",
            "feat!: drop legacy",
            "Misc non conventional",
        ]
        text = render_release_notes("2.0.0", msgs, date="2024-05-01")
        headings = [line for line in text.splitlines() if line.startswith("### ")]
        self.assertEqual(
            headings,
            ["### BREAKING CHANGES", "### Features", "### Bug Fixes", "### Other Changes"],
        )
        self.assertTrue(text.startswith("## [2.0.0] - 2024-05-01\n"))

    def test_scoped_entry_rendering(self) -> None:
        text = render_release_notes("1.1.0", ["feat(api): add search"])
        self.assertIn("- **api:** add search", text)

    def test_breaking_entry_lists_footer_note(self) -> None:
        text = render_release_notes(
            "2.0.0", ["feat(core): new format\n\nBREAKING CHANGE: migrate configs"]
        )
        self.assertIn("### BREAKING CHANGES", text)
        self.assertIn("- **core:** new format", text)
        self.assertIn("  - BREAKING CHANGE: migrate configs", text)
        self.assertNotIn("### Features", text)

    def test_non_conventional_goes_to_other_changes(self) -> None:
        text = render_release_notes("1.0.1", ["Tweak logging"])
        self.assertIn("### Other Changes\n\n- Tweak logging", text)

    def test_empty_sections_omitted(self) -> None:
        text = render_release_notes("1.0.1", ["fix: a"])
        self.assertNotIn("### Features", text)
        self.assertNotIn("### BREAKING CHANGES", text)

    def test_output_is_deterministic_regardless_of_order(self) -> None:
        msgs = ["fix: b", "fix: a", "feat(z): y", "feat(a): x"]
        first = render_release_notes("1.0.0", msgs)
        second = render_release_notes("1.0.0", list(reversed(msgs)))
        self.assertEqual(first, second)
        self.assertLess(first.index("- **a:** x"), first.index("- **z:** y"))
        self.assertLess(first.index("- a\n"), first.index("- b\n"))

    def test_no_date_heading(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", ["feat: start"]).splitlines()[0],
            "## [0.1.0]",
        )

    def test_rejects_malformed_version(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("next", ["fix: a"])


if __name__ == "__main__":
    unittest.main()
