import unittest

from repo_ready.changelog_builder_d26o7b_144 import (
    ConventionalCommit,
    build_release_notes,
    determine_bump,
    next_version,
    parse_commit,
    parse_version,
)


class TestParseCommit(unittest.TestCase):
    def test_type_and_description(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.description, "handle empty input")
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "fix: handle empty input")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: Add thing").type, "feat")

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.description, "add endpoint")

    def test_scoped_commit_with_bang_is_breaking(self) -> None:
        c = parse_commit("refactor(core)!: drop legacy loader")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "core")
        self.assertEqual(c.breaking_notes, ())

    def test_bang_without_scope_is_breaking(self) -> None:
        c = parse_commit("feat!: remove v1 API")
        self.assertTrue(c.breaking)
        self.assertEqual(c.type, "feat")

    def test_breaking_change_footer_is_breaking(self) -> None:
        msg = "feat: new config\n\nBREAKING CHANGE: config keys are renamed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("config keys are renamed",))
        self.assertEqual(c.description, "new config")

    def test_breaking_change_hyphen_footer_and_continuation(self) -> None:
        msg = (
            "fix: tweak\n"
            "\n"
            "Body text here.\n"
            "\n"
            "BREAKING-CHANGE: first line\n"
            "second line\n"
            "Reviewed-by: someone"
        )
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("first line second line",))
        self.assertEqual(c.body, "Body text here.")

    def test_breaking_footer_is_not_mistaken_for_lowercase(self) -> None:
        c = parse_commit("fix: x\n\nbreaking change: lowercase is not a footer")
        self.assertFalse(c.breaking)

    def test_plain_commit_is_not_breaking(self) -> None:
        c = parse_commit("docs: update readme\n\nSome prose.")
        self.assertFalse(c.breaking)
        self.assertEqual(c.body, "Some prose.")

    def test_crlf_message(self) -> None:
        c = parse_commit("feat(ui): button\r\n\r\nBREAKING CHANGE: colour\r\n")
        self.assertEqual(c.scope, "ui")
        self.assertEqual(c.breaking_notes, ("colour",))

    def test_non_conventional_commit(self) -> None:
        c = parse_commit("Merge branch 'main' into dev")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.description, "Merge branch 'main' into dev")
        self.assertFalse(c.breaking)

    def test_empty_scope_is_not_conventional(self) -> None:
        c = parse_commit("fix(): nothing")
        self.assertFalse(c.conventional)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:no space").conventional)

    def test_non_conventional_with_breaking_footer_is_still_breaking(self) -> None:
        c = parse_commit("update things\n\nBREAKING CHANGE: api moved")
        self.assertFalse(c.conventional)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("api moved",))


class TestParseVersion(unittest.TestCase):
    def test_parses_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_invalid(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "a.b.c"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)


class TestDetermineBump(unittest.TestCase):
    def test_no_commits_gives_none(self) -> None:
        self.assertIsNone(determine_bump([]))

    def test_levels(self) -> None:
        self.assertEqual(determine_bump([parse_commit("fix: a")]), "patch")
        self.assertEqual(determine_bump([parse_commit("fix: a"), parse_commit("feat: b")]), "minor")
        self.assertEqual(
            determine_bump([parse_commit("feat: b"), parse_commit("feat!: c")]), "major"
        )

    def test_non_conventional_commit_is_patch(self) -> None:
        self.assertEqual(determine_bump([parse_commit("misc")]), "patch")


class TestNextVersion1x(unittest.TestCase):
    def test_no_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "chore: b"]), "1.2.4")

    def test_minor_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(x): b"]), "1.3.0")

    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix!: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        msg = "fix: a\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_accepts_parsed_commits_and_v_prefix(self) -> None:
        commits = [parse_commit("feat: a")]
        self.assertEqual(next_version("v1.0.0", commits), "1.1.0")

    def test_order_does_not_matter(self) -> None:
        a = ["feat: a", "fix!: b", "fix: c"]
        self.assertEqual(next_version("1.0.0", a), next_version("1.0.0", list(reversed(a))))


class TestNextVersionPre1(unittest.TestCase):
    def test_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix!: a"]), "0.3.0")

    def test_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: a\n\nBREAKING CHANGE: b"]), "0.3.0")

    def test_feature_bumps_patch_not_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat(api): a"]), "0.2.4")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a"]), "0.2.4")

    def test_breaking_plus_feature_still_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: a", "fix!: b"]), "0.3.0")

    def test_never_reaches_1_0_0(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: a"]), "0.10.0")


class TestBuildReleaseNotes(unittest.TestCase):
    def test_sections_in_order(self) -> None:
        commits = [
            "chore: tidy",
            "fix: bug one",
            "feat: shiny",
            "feat(core)!: break things",
            "Merge main",
        ]
        notes = build_release_notes("2.0.0", commits, date="2024-05-01")
        expected = (
            "## [2.0.0] - 2024-05-01\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **core:** break things\n"
            "\n"
            "### Features\n"
            "\n"
            "- shiny\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- bug one\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge main\n"
            "- tidy\n"
        )
        self.assertEqual(notes, expected)

    def test_breaking_footer_commit_listed_once_under_breaking(self) -> None:
        notes = build_release_notes("2.0.0", ["fix: a\n\nBREAKING CHANGE: x"])
        self.assertEqual(notes.count("- a"), 1)
        self.assertIn("### Breaking Changes", notes)
        self.assertNotIn("### Bug Fixes", notes)

    def test_scoped_entries_render_bold_scope(self) -> None:
        notes = build_release_notes("0.1.1", ["fix(parser): edge"])
        self.assertIn("- **parser:** edge", notes)

    def test_no_date_heading(self) -> None:
        self.assertTrue(build_release_notes("1.0.0", ["feat: a"]).startswith("## [1.0.0]\n"))

    def test_deterministic_regardless_of_input_order(self) -> None:
        commits = ["fix: b", "fix: a", "feat: z", "feat: y"]
        self.assertEqual(
            build_release_notes("1.0.0", commits),
            build_release_notes("1.0.0", list(reversed(commits))),
        )

    def test_empty_commit_list(self) -> None:
        self.assertEqual(build_release_notes("1.0.0", []), "## [1.0.0]\n\nNo notable changes.\n")

    def test_empty_sections_are_omitted(self) -> None:
        notes = build_release_notes("1.0.0", ["fix: only"])
        self.assertNotIn("Features", notes)
        self.assertNotIn("Breaking", notes)
        self.assertIn("### Bug Fixes", notes)

    def test_parsed_commit_objects_are_accepted(self) -> None:
        notes = build_release_notes("1.0.0", [ConventionalCommit(
            raw="feat: q", subject="feat: q", conventional=True, type="feat", description="q"
        )])
        self.assertIn("### Features\n\n- q\n", notes)


if __name__ == "__main__":
    unittest.main()
