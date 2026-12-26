import unittest

from repo_ready.changelog_builder_d26o7a_183 import (
    ParsedCommit,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_descriptions, ())

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: Add thing").type, "feat")

    def test_body_is_separated_from_header(self) -> None:
        c = parse_commit("feat: add thing\n\nLonger explanation\nsecond line\n")
        self.assertEqual(c.subject, "add thing")
        self.assertEqual(c.body, "Longer explanation\nsecond line")

    def test_crlf_messages_are_normalized(self) -> None:
        c = parse_commit("fix: one\r\n\r\nbody text\r\n")
        self.assertEqual(c.subject, "one")
        self.assertEqual(c.body, "body text")

    def test_breaking_footer_marks_commit_breaking(self) -> None:
        c = parse_commit(
            "feat(api): replace auth\n\nDetails.\n\n"
            "BREAKING CHANGE: tokens are now opaque\n"
            "and expire after an hour"
        )
        self.assertTrue(c.breaking)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.breaking_descriptions, ("tokens are now opaque and expire after an hour",))
        self.assertEqual(c.body, "Details.")

    def test_breaking_hyphen_footer_is_accepted(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: config key renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_descriptions, ("config key renamed",))

    def test_lowercase_breaking_footer_is_not_a_footer(self) -> None:
        c = parse_commit("fix: x\n\nbreaking change: maybe")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_descriptions, ())

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("refactor!: drop legacy loader")
        self.assertTrue(c.breaking)
        self.assertEqual(c.type, "refactor")
        self.assertEqual(c.breaking_descriptions, ())

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("fix(parser/core): trim spaces")
        self.assertEqual(c.scope, "parser/core")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.subject, "trim spaces")

    def test_scope_with_bang_is_breaking(self) -> None:
        c = parse_commit("feat(cli)!: rename flag")
        self.assertEqual((c.type, c.scope, c.breaking), ("feat", "cli", True))

    def test_non_conventional_message_is_kept_as_is(self) -> None:
        c = parse_commit("Update the README\n\nmore text")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the README")
        self.assertEqual(c.body, "more text")
        self.assertFalse(c.breaking)

    def test_non_conventional_without_colon_space_is_not_parsed(self) -> None:
        self.assertFalse(parse_commit("fix:missing space").conventional)
        self.assertFalse(parse_commit("fix: ").conventional)
        self.assertFalse(parse_commit("(scope): nothing").conventional)

    def test_empty_message_is_non_conventional(self) -> None:
        c = parse_commit("")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "")

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class ParseVersionTests(unittest.TestCase):
    def test_parses_and_accepts_v_prefix(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_invalid(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)


class BumpTests(unittest.TestCase):
    def test_fix_is_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_perf_is_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")

    def test_feat_is_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_breaking_is_major_and_resets_minor_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix!: b"]), "2.0.0")

    def test_breaking_footer_is_major(self) -> None:
        commits = ["fix: a", "chore: b\n\nBREAKING CHANGE: removed x"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_scoped_feat_is_minor(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(ui): button"]), "1.3.0")

    def test_scoped_breaking_is_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(api)!: new shape"]), "2.0.0")

    def test_non_releasable_types_do_not_bump(self) -> None:
        commits = ["docs: a", "chore: b", "refactor: c", "test: d"]
        self.assertIsNone(bump_level(commits))
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Just some text", ""]), "1.2.3")

    def test_non_conventional_with_breaking_footer_is_major(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["Misc\n\nBREAKING CHANGE: gone"]),
            "2.0.0",
        )

    def test_empty_commit_list_keeps_base(self) -> None:
        self.assertEqual(next_version("3.1.4", []), "3.1.4")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: x")]), "1.1.0")

    def test_major_pre_release_zero_rules_breaking_is_minor(self) -> None:
        # Pre-1.0: a breaking change bumps MINOR, not MAJOR.
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_zero_x_feat_bumps_patch(self) -> None:
        # Pre-1.0: a feature bumps PATCH, not MINOR.
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_zero_x_breaking_wins_over_feat_and_fix(self) -> None:
        commits = ["fix: a", "feat: b", "feat!: c"]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_x_without_release_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("0.4.2", ["docs: x"]), "0.4.2")

    def test_zero_x_bump_level_reports_minor_for_breaking(self) -> None:
        self.assertEqual(bump_level(["feat!: x"], "0.9.0"), "minor")
        self.assertEqual(bump_level(["feat!: x"], "1.0.0"), "major")

    def test_one_point_zero_feat_is_minor_not_patch(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat: x"]), "1.1.0")

    def test_v_prefixed_base_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])


class RenderTests(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: tidy",
            "fix: bug one",
            "feat: feature one",
            "docs: readme",
            "feat!: removed thing",
            "perf: faster",
        ]
        out = render_release_notes("2.0.0", commits, date="2024-05-01")
        self.assertEqual(
            out,
            "## [2.0.0] - 2024-05-01\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- removed thing\n"
            "\n"
            "### Features\n"
            "\n"
            "- feature one\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- bug one\n"
            "- faster\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n"
            "- readme\n",
        )

    def test_breaking_footer_description_is_listed(self) -> None:
        out = render_release_notes(
            "2.0.0",
            ["feat(api): new auth\n\nBREAKING CHANGE: old tokens rejected"],
        )
        self.assertIn("- **api:** new auth (BREAKING: old tokens rejected)", out)
        self.assertNotIn("### Features", out)

    def test_breaking_commit_appears_once(self) -> None:
        out = render_release_notes("2.0.0", ["feat!: x", "fix!: y"])
        self.assertEqual(out.count("- x"), 1)
        self.assertEqual(out.count("- y"), 1)
        self.assertNotIn("### Features", out)
        self.assertNotIn("### Bug Fixes", out)

    def test_non_conventional_goes_to_other_changes(self) -> None:
        out = render_release_notes("1.0.1", ["Fix stuff by hand"])
        self.assertEqual(
            out,
            "## [1.0.1]\n\n### Other Changes\n\n- Fix stuff by hand\n",
        )

    def test_scope_is_bolded(self) -> None:
        out = render_release_notes("1.1.0", ["feat(ui): modal"])
        self.assertIn("- **ui:** modal", out)

    def test_no_date_means_no_date_suffix(self) -> None:
        self.assertTrue(render_release_notes("1.0.0", ["fix: a"]).startswith("## [1.0.0]\n"))

    def test_empty_release_says_no_notable_changes(self) -> None:
        out = render_release_notes("1.0.0", [])
        self.assertEqual(out, "## [1.0.0]\n\nNo notable changes.\n")

    def test_order_within_section_follows_input(self) -> None:
        out = render_release_notes("1.0.0", ["fix: b", "fix: a"])
        self.assertLess(out.index("- b"), out.index("- a"))

    def test_deterministic(self) -> None:
        commits = ["feat: a", "fix!: b", "docs: c"]
        self.assertEqual(
            render_release_notes("2.0.0", commits, date="2024-01-01"),
            render_release_notes("2.0.0", commits, date="2024-01-01"),
        )

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("nope", ["fix: a"])


class ParsedCommitTypeTests(unittest.TestCase):
    def test_is_frozen_dataclass(self) -> None:
        c = parse_commit("fix: a")
        self.assertIsInstance(c, ParsedCommit)
        with self.assertRaises(Exception):
            c.type = "feat"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
