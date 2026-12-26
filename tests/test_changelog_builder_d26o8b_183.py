import unittest

from repo_ready.changelog_builder_d26o8b_183 import (
    Commit,
    ParsedCommit,
    build_changelog,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        parsed = parse_commit("feat: add export", "abc1234")
        self.assertTrue(parsed.conventional)
        self.assertEqual(parsed.type, "feat")
        self.assertIsNone(parsed.scope)
        self.assertEqual(parsed.subject, "add export")
        self.assertFalse(parsed.breaking)
        self.assertIsNone(parsed.breaking_description)
        self.assertEqual(parsed.body, "")
        self.assertEqual(parsed.footers, {})
        self.assertEqual(parsed.sha, "abc1234")

    def test_scope_is_parsed(self) -> None:
        parsed = parse_commit("fix(parser): handle empty input")
        self.assertTrue(parsed.conventional)
        self.assertEqual(parsed.type, "fix")
        self.assertEqual(parsed.scope, "parser")
        self.assertEqual(parsed.subject, "handle empty input")
        self.assertFalse(parsed.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: loud").type, "feat")

    def test_bang_marks_breaking_and_subject_is_description(self) -> None:
        parsed = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.scope, "api")
        self.assertEqual(parsed.breaking_description, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        message = (
            "refactor: rewrite loader\n"
            "\n"
            "Body text here.\n"
            "\n"
            "BREAKING CHANGE: config keys were renamed"
        )
        parsed = parse_commit(message)
        self.assertTrue(parsed.conventional)
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.breaking_description, "config keys were renamed")
        self.assertEqual(parsed.body, "Body text here.")
        self.assertEqual(
            parsed.footers, {"BREAKING CHANGE": ["config keys were renamed"]}
        )

    def test_breaking_hyphen_footer_and_bang_together(self) -> None:
        parsed = parse_commit("feat!: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.breaking_description, "y")

    def test_breaking_footer_text_outside_footer_block_is_not_breaking(self) -> None:
        parsed = parse_commit("fix: note\n\nBREAKING CHANGE was discussed earlier")
        self.assertFalse(parsed.breaking)
        self.assertEqual(parsed.body, "BREAKING CHANGE was discussed earlier")

    def test_other_footers_are_collected(self) -> None:
        parsed = parse_commit("fix: thing\n\nReviewed-by: Ann\nRefs: #12")
        self.assertFalse(parsed.breaking)
        self.assertEqual(parsed.footers, {"Reviewed-by": ["Ann"], "Refs": ["#12"]})

    def test_non_conventional_message(self) -> None:
        parsed = parse_commit("Update the readme", "f00ba12")
        self.assertFalse(parsed.conventional)
        self.assertIsNone(parsed.type)
        self.assertIsNone(parsed.scope)
        self.assertIsNone(parsed.subject)
        self.assertFalse(parsed.breaking)
        self.assertEqual(parsed.message, "Update the readme")
        self.assertEqual(parsed.sha, "f00ba12")

    def test_missing_subject_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:").conventional)
        self.assertFalse(parse_commit("feat:   ").conventional)

    def test_empty_message_is_not_conventional(self) -> None:
        parsed = parse_commit("")
        self.assertFalse(parsed.conventional)
        self.assertEqual(parsed.sha, "")

    def test_empty_scope_is_none(self) -> None:
        parsed = parse_commit("fix(): tidy")
        self.assertTrue(parsed.conventional)
        self.assertIsNone(parsed.scope)

    def test_crlf_message_is_normalized(self) -> None:
        parsed = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.breaking_description, "b")

    def test_non_string_inputs_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_commit("feat: x", 7)  # type: ignore[arg-type]

    def test_parse_commits_preserves_order_and_rejects_bad_items(self) -> None:
        parsed = parse_commits(
            [Commit("a1", "feat: one"), Commit("b2", "chore: two")]
        )
        self.assertEqual([p.sha for p in parsed], ["a1", "b2"])
        self.assertEqual([p.type for p in parsed], ["feat", "chore"])
        with self.assertRaises(TypeError):
            parse_commits(["feat: raw string"])  # type: ignore[list-item]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", [Commit("a", "fix: x")]), "1.2.4")

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", [Commit("a", "perf: x")]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        commits = [Commit("a", "fix: x"), Commit("b", "feat(ui): y")]
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")

    def test_breaking_bang_bumps_major_and_resets(self) -> None:
        commits = [Commit("a", "feat: x"), Commit("b", "fix!: y")]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = [Commit("a", "chore: x\n\nBREAKING CHANGE: gone")]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = [Commit("a", "docs: x"), Commit("b", "Random message")]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("4.5.6", []), "4.5.6")

    def test_prerelease_and_build_of_base_are_dropped(self) -> None:
        self.assertEqual(next_version("1.2.3-rc.1", []), "1.2.3")
        self.assertEqual(
            next_version("1.2.3+build.4", [Commit("a", "feat: x")]), "1.3.0"
        )

    def test_v_prefix_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", [Commit("a", "fix: x")]), "1.2.4")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        commits = [Commit("a", "feat!: x")]
        self.assertEqual(next_version("0.3.2", commits), "0.4.0")

    def test_zero_x_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.2", [Commit("a", "feat: x")]), "0.4.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.3.2", [Commit("a", "fix: x")]), "0.3.3")

    def test_zero_x_breaking_and_feat_together_only_bump_minor_once(self) -> None:
        commits = [Commit("a", "feat: x"), Commit("b", "fix!: y")]
        self.assertEqual(next_version("0.3.2", commits), "0.4.0")

    def test_zero_zero_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.0.1", [Commit("a", "fix!: x")]), "0.1.0")

    def test_parsed_commits_are_accepted(self) -> None:
        parsed = parse_commit("feat: x", "a")
        self.assertIsInstance(parsed, ParsedCommit)
        self.assertEqual(next_version("1.0.0", [parsed]), "1.1.0")

    def test_invalid_base_raises_value_error(self) -> None:
        for base in ("", "1.2", "1.2.3.4", "a.b.c", "01.2.3", "1.2.3-"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])

    def test_non_string_base_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, [])  # type: ignore[arg-type]

    def test_bad_commit_item_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: x"])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_single_fix_with_scope_and_short_sha(self) -> None:
        notes = render_release_notes(
            "1.2.4", [Commit("abc1234def", "fix(api): handle nulls")]
        )
        self.assertEqual(
            notes, "## 1.2.4\n\n### Fixes\n\n- **api:** handle nulls (abc1234)\n"
        )

    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            Commit("1", "chore: tidy"),
            Commit("2", "fix: small"),
            Commit("3", "feat: shiny"),
            Commit("4", "feat!: remove old api"),
            Commit("5", "Misc text"),
        ]
        notes = render_release_notes("2.0.0", commits)
        self.assertEqual(
            notes,
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- remove old api\n"
            "\n"
            "### Features\n"
            "\n"
            "- shiny (3)\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- small (2)\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy (1)\n"
            "- Misc text (5)\n",
        )

    def test_breaking_footer_uses_footer_text_and_is_not_repeated(self) -> None:
        commits = [Commit("9", "feat(core): new loader\n\nBREAKING CHANGE: old files fail")]
        notes = render_release_notes("3.0.0", commits)
        self.assertIn("### Breaking Changes\n\n- **core:** old files fail\n", notes)
        self.assertNotIn("### Features", notes)

    def test_commits_without_sha_have_no_suffix(self) -> None:
        notes = render_release_notes("0.1.0", [Commit("", "feat: start")])
        self.assertEqual(notes, "## 0.1.0\n\n### Features\n\n- start\n")

    def test_empty_commit_list_renders_heading_only(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n")

    def test_rendering_is_deterministic(self) -> None:
        commits = [Commit("1", "fix: a"), Commit("2", "feat: b")]
        self.assertEqual(
            render_release_notes("1.0.1", commits),
            render_release_notes("1.0.1", commits),
        )

    def test_empty_or_non_string_version_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("", [])
        with self.assertRaises(ValueError):
            render_release_notes("   ", [])
        with self.assertRaises(TypeError):
            render_release_notes(None, [])  # type: ignore[arg-type]


class TestBuildChangelog(unittest.TestCase):
    def test_zero_x_build_combines_version_and_notes(self) -> None:
        result = build_changelog("0.3.2", [Commit("abcdef12", "feat!: new core")])
        self.assertEqual(result["version"], "0.4.0")
        self.assertEqual(
            result["notes"],
            "## 0.4.0\n\n### Breaking Changes\n\n- new core\n",
        )

    def test_no_releasable_commits_still_returns_notes(self) -> None:
        result = build_changelog("1.0.0", [Commit("a", "docs: x")])
        self.assertEqual(result["version"], "1.0.0")
        self.assertEqual(result["notes"], "## 1.0.0\n\n### Other Changes\n\n- x (a)\n")


if __name__ == "__main__":
    unittest.main()
