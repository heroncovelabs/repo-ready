import unittest

from repo_ready.changelog_builder_d25o5_196 import (
    bump_level,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        c = parse_commit("feat(api): add export endpoint")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.subject, "add export endpoint")
        self.assertFalse(c.breaking)

    def test_type_without_scope(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("refactor(core)!: drop legacy loader")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "drop legacy loader")
        self.assertEqual(c.scope, "core")

    def test_breaking_change_footer_marks_breaking(self) -> None:
        msg = "feat: new config format\n\nBREAKING CHANGE: config.toml replaces config.ini"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config.toml replaces config.ini")
        self.assertEqual(c.type, "feat")

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        c = parse_commit("fix: rename flag\n\nBREAKING-CHANGE: --foo is now --bar")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "--foo is now --bar")

    def test_breaking_footer_is_not_body(self) -> None:
        msg = "feat: x\n\nSome explanation.\n\nBREAKING CHANGE: removed y\nReviewed-by: Z"
        c = parse_commit(msg)
        self.assertEqual(c.body, "Some explanation.")
        self.assertEqual(
            c.footers,
            (("BREAKING CHANGE", "removed y"), ("Reviewed-by", "Z")),
        )

    def test_non_breaking_footer_does_not_mark_breaking(self) -> None:
        c = parse_commit("fix: x\n\nRefs: #12")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Refs", "#12"),))

    def test_scoped_commit_entry_and_scope_grouping(self) -> None:
        notes = render_release_notes("1.1.0", ["feat(ui): add dark mode", "fix(db): retry"])
        self.assertIn("- **ui:** add dark mode", notes)
        self.assertIn("- **db:** retry", notes)

    def test_non_conventional_commit_is_not_conventional(self) -> None:
        c = parse_commit("Update the readme")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Update the readme")

    def test_non_conventional_commit_does_not_bump(self) -> None:
        self.assertIsNone(bump_level(["Update the readme", "WIP stuff"]))
        self.assertEqual(next_version("1.2.3", ["Merge branch 'x'"]), "1.2.3")

    def test_non_conventional_commit_lands_in_other_changes(self) -> None:
        notes = render_release_notes("1.2.4", ["Tidy imports"])
        self.assertIn("### Other changes\n\n- Tidy imports", notes)
        self.assertNotIn("### Features", notes)
        self.assertNotIn("### Fixes", notes)

    def test_non_conventional_message_with_colon_is_not_conventional(self) -> None:
        # Spaces in the type make it non-conventional even with a colon.
        c = parse_commit("Release notes: updated")
        self.assertFalse(c.conventional)

    def test_crlf_message_is_parsed(self) -> None:
        c = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertEqual(c.subject, "a")
        self.assertEqual(c.breaking_description, "b")


class TestNextVersion(unittest.TestCase):
    def test_patch_from_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_minor_from_feat(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x", "feat: y"]), "1.3.0")

    def test_major_from_breaking_footer(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: y\n\nBREAKING CHANGE: z"]), "2.0.0")

    def test_major_from_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: y", "feat: z"]), "2.0.0")

    def test_perf_is_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["perf: faster"]), "1.2.4")

    def test_docs_and_chore_do_not_release(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "chore: y"]), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("0.4.0", []), "0.4.0")

    def test_accepts_v_prefixed_base(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: x"]), "1.0.1")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: x"])

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: drop api"]), "0.5.0")
        self.assertEqual(bump_level(["feat: y\n\nBREAKING CHANGE: z"], "0.4.2"), "minor")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING-CHANGE: moved"]),
            "0.5.0",
        )

    def test_zero_x_feat_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: new thing"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: small"]), "0.4.3")

    def test_zero_x_does_not_leave_major_zero(self) -> None:
        self.assertTrue(next_version("0.9.9", ["feat!: x"]).startswith("0.10."))

    def test_one_x_breaking_still_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat!: x"]), "2.0.0")

    def test_one_x_feat_still_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat: x"]), "1.5.0")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: bump deps",
            "fix: crash on start",
            "feat: add search",
            "feat!: remove v1 api",
            "Misc tidy",
        ]
        notes = render_release_notes("2.0.0", commits, "2024-05-01")
        self.assertEqual(
            notes,
            "## 2.0.0 - 2024-05-01\n\n"
            "### Breaking changes\n\n"
            "- remove v1 api\n"
            "  - BREAKING: remove v1 api\n\n"
            "### Features\n\n"
            "- add search\n\n"
            "### Fixes\n\n"
            "- crash on start\n\n"
            "### Other changes\n\n"
            "- Misc tidy\n"
            "- bump deps\n",
        )

    def test_breaking_feature_listed_only_under_breaking(self) -> None:
        notes = render_release_notes("2.0.0", ["feat!: x"])
        self.assertEqual(notes.count("- x"), 1)
        self.assertNotIn("### Features", notes)

    def test_breaking_footer_description_rendered(self) -> None:
        notes = render_release_notes("2.0.0", ["fix: a\n\nBREAKING CHANGE: b is gone"])
        self.assertIn("- a\n  - BREAKING: b is gone", notes)

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: only"])
        self.assertNotIn("Breaking", notes)
        self.assertNotIn("Features", notes)
        self.assertNotIn("Other", notes)

    def test_output_is_independent_of_input_order(self) -> None:
        a = ["fix(b): two", "fix(a): one", "feat: z", "feat(q): y"]
        self.assertEqual(
            render_release_notes("1.1.0", a),
            render_release_notes("1.1.0", list(reversed(a))),
        )

    def test_is_deterministic_across_calls(self) -> None:
        a = ["feat: x", "fix: y"]
        self.assertEqual(render_release_notes("1.1.0", a), render_release_notes("1.1.0", a))

    def test_heading_without_date(self) -> None:
        self.assertTrue(render_release_notes("1.0.0", ["fix: x"]).startswith("## 1.0.0\n"))


class TestBuildRelease(unittest.TestCase):
    def test_build_release_combines_version_and_notes(self) -> None:
        r = build_release("0.4.0", ["feat: a", "fix!: b"], "2024-01-02")
        self.assertEqual(r.base_version, "0.4.0")
        self.assertEqual(r.bump, "minor")
        self.assertEqual(r.version, "0.5.0")
        self.assertIn("## 0.5.0 - 2024-01-02", r.notes)
        self.assertIn("### Breaking changes", r.notes)


if __name__ == "__main__":
    unittest.main()
