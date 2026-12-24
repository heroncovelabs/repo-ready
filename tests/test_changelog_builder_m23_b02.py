import unittest

from repo_ready.changelog_builder_m23_b02 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    parse_semver,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self):
        c = parse_commit("feat: add export")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add export")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_scoped_commit_and_type_lowercased(self):
        c = parse_commit("Fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle empty input")

    def test_empty_scope_becomes_none(self):
        c = parse_commit("chore(): tidy")
        self.assertEqual(c.type, "chore")
        self.assertIsNone(c.scope)

    def test_bang_marks_breaking(self):
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertIsNone(c.breaking_description)

    def test_breaking_change_footer(self):
        msg = "fix: change defaults\n\nSome body.\n\nBREAKING CHANGE: config key renamed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.breaking_description, "config key renamed")

    def test_breaking_change_footer_hyphen_variant(self):
        c = parse_commit("feat: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "removed y")

    def test_breaking_footer_on_non_conventional_message(self):
        c = parse_commit("misc update\n\nBREAKING CHANGE: gone")
        self.assertFalse(c.conventional)
        self.assertTrue(c.breaking)

    def test_crlf_line_endings(self):
        c = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(c.breaking)
        self.assertEqual(c.subject, "a")

    def test_non_conventional_message(self):
        c = parse_commit("Update README")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update README")
        self.assertFalse(c.breaking)

    def test_missing_space_after_colon_is_not_conventional(self):
        c = parse_commit("feat:no space")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)

    def test_empty_message(self):
        c = parse_commit("")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "")

    def test_non_string_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_result_is_frozen_dataclass(self):
        c = parse_commit("feat: a")
        self.assertIsInstance(c, ConventionalCommit)
        with self.assertRaises(Exception):
            c.type = "fix"  # type: ignore[misc]


class ParseSemverTests(unittest.TestCase):
    def test_parses_plain_and_v_prefixed(self):
        self.assertEqual(parse_semver("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_semver("v0.10.0"), (0, 10, 0))

    def test_rejects_invalid(self):
        for bad in ["1.2", "1.2.3.4", "01.2.3", "1.2.3-rc1", "a.b.c", ""]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_semver(bad)

    def test_non_string_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_semver(1)  # type: ignore[arg-type]


class NextVersionTests(unittest.TestCase):
    def test_fix_bumps_patch(self):
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self):
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_breaking_bang_bumps_major(self):
        self.assertEqual(next_version("1.2.3", ["feat!: drop"]), "2.0.0")

    def test_breaking_footer_bumps_major(self):
        msg = "fix: x\n\nBREAKING CHANGE: y"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_breaking_wins_over_feat(self):
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix!: b"]), "2.0.0")

    def test_non_conventional_commits_bump_patch(self):
        self.assertEqual(next_version("1.2.3", ["Update docs"]), "1.2.4")

    def test_scoped_commits_follow_type(self):
        self.assertEqual(next_version("1.2.3", ["feat(ui): x"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix(core): y"]), "1.2.4")

    def test_no_commits_returns_base(self):
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_parsed_commits(self):
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_v_prefixed_base_returns_plain_version(self):
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_invalid_base_raises(self):
        with self.assertRaises(ValueError):
            next_version("1.0", ["fix: a"])

    def test_zero_x_breaking_bumps_minor(self):
        self.assertEqual(next_version("0.4.2", ["feat!: drop"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_zero_x_feat_bumps_minor(self):
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")

    def test_zero_x_fix_bumps_patch(self):
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")

    def test_zero_x_never_reaches_one(self):
        self.assertEqual(next_version("0.9.9", ["feat!: a"]), "0.10.0")

    def test_zero_zero_x_breaking(self):
        self.assertEqual(next_version("0.0.0", ["fix!: a"]), "0.1.0")

    def test_one_point_zero_breaking_goes_to_two(self):
        self.assertEqual(next_version("1.0.0", ["fix!: a"]), "2.0.0")


class RenderReleaseNotesTests(unittest.TestCase):
    def test_sections_in_fixed_order(self):
        commits = [
            "chore: tidy",
            "fix: bug",
            "feat: thing",
            "feat!: breaking thing",
            "Update docs",
        ]
        out = render_release_notes("2.0.0", commits)
        self.assertEqual(
            out,
            "## 2.0.0\n\n"
            "### Breaking Changes\n"
            "- breaking thing\n\n"
            "### Features\n"
            "- thing\n\n"
            "### Fixes\n"
            "- bug\n\n"
            "### Other Changes\n"
            "- Update docs\n"
            "- tidy\n",
        )

    def test_breaking_commit_listed_once(self):
        out = render_release_notes("2.0.0", ["feat: a\n\nBREAKING CHANGE: b"])
        self.assertEqual(out.count("- a"), 1)
        self.assertNotIn("### Features", out)

    def test_scope_rendered_in_bold(self):
        out = render_release_notes("1.1.0", ["feat(api): add route"])
        self.assertIn("- **api:** add route", out)

    def test_deterministic_regardless_of_input_order(self):
        a = ["fix(b): two", "fix(a): one", "fix: zero"]
        b = list(reversed(a))
        self.assertEqual(render_release_notes("1.0.1", a), render_release_notes("1.0.1", b))

    def test_empty_commits_render_placeholder(self):
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n")

    def test_invalid_version_raises(self):
        with self.assertRaises(ValueError):
            render_release_notes("v", ["fix: a"])


if __name__ == "__main__":
    unittest.main()
