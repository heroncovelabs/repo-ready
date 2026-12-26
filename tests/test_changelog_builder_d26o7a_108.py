import unittest

from repo_ready.changelog_builder_d26o7a_108 import (
    bump_level,
    build_release,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("feat: add export")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add export")
        self.assertFalse(c.breaking)

    def test_type_is_lowercased_and_subject_trimmed(self) -> None:
        c = parse_commit("FIX:   trim spaces   ")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.subject, "trim spaces")

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle empty input")

    def test_scoped_commit_renders_scope_prefix(self) -> None:
        notes = render_release_notes("1.0.1", ["fix(parser): handle empty input"])
        self.assertIn("- **parser:** handle empty input", notes)

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_breaking_change_footer_sets_breaking_and_description(self) -> None:
        msg = "feat: new auth\n\nBody text here.\n\nBREAKING CHANGE: tokens are now opaque"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "tokens are now opaque")
        self.assertEqual(c.body, "Body text here.")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "tokens are now opaque"),))

    def test_breaking_hyphen_footer_is_recognised(self) -> None:
        c = parse_commit("fix: rework\n\nBREAKING-CHANGE: config keys renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config keys renamed")

    def test_breaking_footer_is_case_sensitive_token(self) -> None:
        # Only the uppercase footer token marks a breaking change.
        c = parse_commit("fix: rework\n\nBreaking change: maybe")
        self.assertFalse(c.breaking)

    def test_multiline_footer_value_is_joined(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first line\n  second line"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_description, "first line\nsecond line")

    def test_non_footer_trailing_paragraph_stays_in_body(self) -> None:
        c = parse_commit("fix: a\n\nSome explanation.\n\nMore words.")
        self.assertEqual(c.body, "Some explanation.\n\nMore words.")
        self.assertEqual(c.footers, ())

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the README\n\nDetails.")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertEqual(c.header, "Update the README")

    def test_empty_subject_or_missing_colon_is_non_conventional(self) -> None:
        self.assertTrue(parse_commit("feat:no space after colon").conventional)
        self.assertFalse(parse_commit("feat:").conventional)
        self.assertFalse(parse_commit("feat!").conventional)
        self.assertFalse(parse_commit("").conventional)

    def test_crlf_and_surrounding_blank_lines(self) -> None:
        c = parse_commit("\n\r\nfix: crlf\r\n\r\nBREAKING CHANGE: x\r\n\r\n")
        self.assertEqual(c.subject, "crlf")
        self.assertTrue(c.breaking)


class TestParseVersion(unittest.TestCase):
    def test_parses_core_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_non_semver(self) -> None:
        for bad in ("1.2", "1.2.3.4", "a.b.c", "01.2.3"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_version(bad)


class TestNextVersionStable(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: x", "fix: y"]), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: x", "feat: y"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x\n\nBREAKING CHANGE: y"]), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "chore: y"]), "1.2.3")
        self.assertEqual(next_version("v1.2.3", []), "1.2.3")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Random message"]), "1.2.3")

    def test_bump_level_ordering(self) -> None:
        self.assertEqual(bump_level([parse_commit("docs: x")]), "none")
        self.assertEqual(bump_level([parse_commit("fix: x"), parse_commit("feat: y")]), "minor")


class TestNextVersionZeroMajor(unittest.TestCase):
    def test_breaking_bumps_minor_in_0x(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")

    def test_breaking_footer_bumps_minor_in_0x(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_feat_bumps_patch_in_0x(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(core): new thing"]), "0.4.3")

    def test_fix_bumps_patch_in_0x(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_breaking_wins_over_feat_in_0x(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "fix!: b"]), "0.5.0")

    def test_0x_no_releasable_keeps_version(self) -> None:
        self.assertEqual(next_version("0.4.2", ["chore: x"]), "0.4.2")

    def test_1x_breaking_still_bumps_major(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: x"]), "2.0.0")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        msgs = [
            "chore: tidy",
            "fix: a bug",
            "feat: a feature",
            "feat!: removed thing",
            "Not conventional at all",
        ]
        notes = render_release_notes("2.0.0", msgs)
        order = [
            "### Breaking changes",
            "### Features",
            "### Fixes",
            "### Other changes",
        ]
        positions = [notes.index(h) for h in order]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("## 2.0.0", notes)
        self.assertIn("- removed thing", notes.split("### Features")[0])
        self.assertIn("- a feature", notes)
        self.assertIn("- a bug", notes)
        self.assertIn("- tidy", notes)
        self.assertIn("- Not conventional at all", notes)

    def test_breaking_commit_listed_only_once(self) -> None:
        notes = render_release_notes("2.0.0", ["feat!: x"])
        self.assertEqual(notes.count("- x"), 1)
        self.assertNotIn("### Features", notes)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: only"])
        self.assertNotIn("### Breaking changes", notes)
        self.assertNotIn("### Features", notes)
        self.assertNotIn("### Other changes", notes)
        self.assertIn("### Fixes", notes)

    def test_date_is_optional_in_heading(self) -> None:
        self.assertTrue(render_release_notes("1.0.0", ["fix: a"]).startswith("## 1.0.0\n"))
        self.assertTrue(
            render_release_notes("1.0.0", ["fix: a"], date="2024-05-01").startswith("## 1.0.0 - 2024-05-01\n")
        )

    def test_output_is_deterministic_and_keeps_input_order(self) -> None:
        msgs = ["fix: b", "fix: a", "fix(x): c"]
        first = render_release_notes("1.0.1", msgs)
        self.assertEqual(first, render_release_notes("1.0.1", list(msgs)))
        self.assertLess(first.index("- b"), first.index("- a"))

    def test_scoped_entry_format(self) -> None:
        notes = render_release_notes("0.5.0", ["feat(cli)!: rename flag"])
        self.assertIn("- **cli:** rename flag", notes)


class TestBuildRelease(unittest.TestCase):
    def test_build_release_combines_version_and_notes(self) -> None:
        r = build_release("0.4.2", ["feat(core): new", "fix: y"], date="2024-01-02")
        self.assertEqual(r.version, "0.4.3")
        self.assertEqual(r.previous_version, "0.4.2")
        self.assertEqual(r.bump, "minor")
        self.assertTrue(r.markdown.startswith("## 0.4.3 - 2024-01-02\n"))
        self.assertIn("- **core:** new", r.markdown)


if __name__ == "__main__":
    unittest.main()
