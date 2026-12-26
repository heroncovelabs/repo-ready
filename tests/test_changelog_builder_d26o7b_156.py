import unittest

from repo_ready.changelog_builder_d26o7b_156 import (
    determine_bump,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        c = parse_commit("feat(api): add pagination")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.subject, "add pagination")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, ())

    def test_type_is_lowercased_and_scope_optional(self) -> None:
        c = parse_commit("FIX: handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")

    def test_scoped_commit_keeps_scope_in_entry(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix(parser): trim spaces")])
        self.assertIn("- **parser:** trim spaces", notes)

    def test_breaking_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(core)!: drop python 3.9")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "core")
        self.assertEqual(c.breaking_descriptions, ())

    def test_breaking_change_footer_is_detected(self) -> None:
        msg = "feat: new config\n\nBody text.\n\nBREAKING CHANGE: config file moved to ./cfg"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_descriptions, ("config file moved to ./cfg",))
        self.assertEqual(c.body, "Body text.")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "config file moved to ./cfg"),))

    def test_breaking_change_hyphen_footer_is_detected(self) -> None:
        c = parse_commit("fix: rename flag\n\nBREAKING-CHANGE: --old removed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_descriptions, ("--old removed",))

    def test_multiline_breaking_footer_keeps_continuation(self) -> None:
        msg = "fix: x\n\nBREAKING CHANGE: first line\nsecond line"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_descriptions, ("first line\nsecond line",))

    def test_non_breaking_footer_is_not_breaking(self) -> None:
        c = parse_commit("fix: x\n\nReviewed-by: Someone\nRefs #12")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Reviewed-by", "Someone"), ("Refs", "12")))

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the README\n\nMore details here.")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the README")
        self.assertFalse(c.breaking)

    def test_non_conventional_commit_does_not_bump_version(self) -> None:
        commits = ["Merge branch 'main'", "wip stuff", "feat(x)!: nope but conventional"]
        self.assertEqual(next_version("1.2.3", commits[:2]), "1.2.3")
        self.assertIsNone(determine_bump(commits[:2], "1.2.3"))

    def test_non_conventional_commit_is_listed_under_other_changes(self) -> None:
        notes = render_release_notes("1.2.4", ["Tidy things up"])
        self.assertIn("### Other changes", notes)
        self.assertIn("- Tidy things up", notes)

    def test_invalid_scope_makes_message_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): empty scope").conventional)


class TestVersionParsing(unittest.TestCase):
    def test_parse_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_non_plain_versions(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "01.2.3", "a.b.c"):
            with self.subTest(version=bad), self.assertRaises(ValueError):
                parse_version(bad)


class TestNextVersion(unittest.TestCase):
    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["fix: a", "feat: b\n\nBREAKING CHANGE: gone"]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")
        self.assertEqual(determine_bump(commits, "1.4.2"), "major")

    def test_bang_bumps_major(self) -> None:
        self.assertEqual(next_version("2.1.0", ["refactor(core)!: rewrite"]), "3.0.0")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat: a", "fix: b"]), "1.5.0")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix(api): a"]), "1.4.3")

    def test_no_releasable_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.4.2", ["docs: readme", "chore: deps"]), "1.4.2")
        self.assertIsNone(determine_bump(["docs: readme"], "1.4.2"))

    def test_zero_x_breaking_change_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: new api"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(ui): button"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: crash"]), "0.4.3")

    def test_zero_x_never_jumps_to_one_implicitly(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: break"]), "0.10.0")

    def test_one_x_feature_is_not_pre_1_0_rule(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat: x"]), "1.1.0")

    def test_accepts_raw_messages_and_parsed_commits(self) -> None:
        raw = "feat: x"
        self.assertEqual(next_version("1.0.0", [raw]), next_version("1.0.0", [parse_commit(raw)]))


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: bump deps",
            "fix: crash on start",
            "feat: add search",
            "feat!: drop legacy api",
            "Random commit",
        ]
        notes = render_release_notes("2.0.0", commits, date="2026-01-02")
        expected = (
            "## [2.0.0] - 2026-01-02\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- drop legacy api\n"
            "\n"
            "### Features\n"
            "\n"
            "- add search\n"
            "\n"
            "### Bug fixes\n"
            "\n"
            "- crash on start\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- bump deps\n"
            "- Random commit\n"
        )
        self.assertEqual(notes, expected)

    def test_breaking_footer_commit_goes_to_breaking_section(self) -> None:
        notes = render_release_notes("2.0.0", ["fix(db): x\n\nBREAKING CHANGE: schema"])
        self.assertIn("### Breaking changes", notes)
        self.assertNotIn("### Bug fixes", notes)

    def test_empty_sections_are_omitted_and_no_date_when_absent(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## [1.0.1]\n\n### Bug fixes\n\n- a\n")

    def test_output_is_deterministic(self) -> None:
        commits = ["feat(a): one", "fix: two", "feat(b): three"]
        self.assertEqual(
            render_release_notes("1.1.0", commits),
            render_release_notes("1.1.0", list(commits)),
        )
        self.assertEqual(
            render_release_notes("1.1.0", commits),
            render_release_notes("1.1.0", commits),
        )


if __name__ == "__main__":
    unittest.main()
