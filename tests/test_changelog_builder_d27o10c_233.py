import unittest

from repo_ready.changelog_builder_d27o10c_233 import (
    build_changelog,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        c = parse_commit("feat: add login")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add login")
        self.assertFalse(c.breaking)
        self.assertEqual(c.group, "Features")

    def test_scoped_commit_and_type_lowercased(self) -> None:
        c = parse_commit("FIX(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.group, "Fixes")

    def test_blank_scope_becomes_none(self) -> None:
        c = parse_commit("docs(): fix typo")
        self.assertIsNone(c.scope)

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "")
        self.assertEqual(c.group, "Breaking Changes")

    def test_breaking_change_footer(self) -> None:
        msg = "feat: new auth\n\nBody text.\n\nBREAKING CHANGE: tokens changed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "tokens changed")
        self.assertEqual(c.body, "Body text.")
        self.assertEqual(c.group, "Breaking Changes")

    def test_breaking_hyphen_footer(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: config moved")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config moved")

    def test_other_type_goes_to_other_changes(self) -> None:
        c = parse_commit("chore: bump tooling")
        self.assertEqual(c.group, "Other Changes")

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update README")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertEqual(c.subject, "Update README")
        self.assertFalse(c.breaking)
        self.assertEqual(c.group, "Other Changes")

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]
        for empty in ("", "   \n  "):
            with self.subTest(empty=empty), self.assertRaises(ValueError):
                parse_commit(empty)


class TestParseVersion(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_invalid(self) -> None:
        for bad in ("1.2", "1.2.3.4", "01.0.0", "a.b.c", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)
        with self.assertRaises(TypeError):
            parse_version(1)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        msg = "feat(core): x\n\nBREAKING CHANGE: removed y"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_scoped_commits_count_the_same(self) -> None:
        self.assertEqual(next_version("2.0.0", ["feat(ui): button"]), "2.1.0")

    def test_no_relevant_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_non_conventional_only_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Update README"]), "1.2.3")

    def test_chore_commit_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: tidy"]), "1.2.4")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_one_zero_zero_breaking_goes_to_two(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: x"]), "2.0.0")

    def test_breaking_outranks_feature_in_zero_x(self) -> None:
        # Breaking rule wins over the feature rule: minor bump, not patch.
        msgs = ["feat: a", "fix(core)!: b\n\nBREAKING CHANGE: c"]
        self.assertEqual(next_version("0.4.2", msgs), "0.5.0")

    def test_bang_and_footer_together_bump_once(self) -> None:
        msg = "feat!: x\n\nBREAKING CHANGE: y"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_empty_message_list_through_build_changelog(self) -> None:
        version, notes = build_changelog("1.2.3", [])
        self.assertEqual(version, "1.2.3")
        self.assertEqual(notes, "## [1.2.3]\n")

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version("1.2.3", "fix: a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.2.3", [None])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_ordered_and_scoped(self) -> None:
        messages = [
            "fix: crash on start",
            "chore: update ci",
            "feat(api): add export",
            "feat!: drop legacy",
            "Tidy things",
        ]
        expected = (
            "## [2.0.0] - 2026-01-02\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop legacy\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add export\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash on start\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- update ci\n"
            "- Tidy things\n"
        )
        self.assertEqual(render_release_notes("2.0.0", messages, "2026-01-02"), expected)

    def test_empty_groups_are_omitted_and_no_date(self) -> None:
        expected = "## [1.0.1]\n\n### Fixes\n\n- a\n"
        self.assertEqual(render_release_notes("1.0.1", ["fix: a"]), expected)

    def test_v_prefix_is_stripped_from_heading(self) -> None:
        self.assertTrue(render_release_notes("v1.0.1", []).startswith("## [1.0.1]"))

    def test_invalid_version_or_date(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0", [])
        for bad in ("2024-02-30", "2024-1-01", "yesterday"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_release_notes("1.0.0", [], bad)

    def test_deterministic(self) -> None:
        msgs = ["fix: b", "feat: a"]
        self.assertEqual(render_release_notes("1.0.0", msgs), render_release_notes("1.0.0", msgs))


class TestBuildChangelog(unittest.TestCase):
    def test_zero_x_build(self) -> None:
        version, notes = build_changelog("0.3.1", ["feat!: new api"], "2026-03-04")
        self.assertEqual(version, "0.4.0")
        self.assertEqual(
            notes,
            "## [0.4.0] - 2026-03-04\n\n### Breaking Changes\n\n- new api\n",
        )


if __name__ == "__main__":
    unittest.main()
