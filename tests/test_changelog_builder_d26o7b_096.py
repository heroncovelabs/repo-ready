import unittest

from repo_ready.changelog_builder_d26o7b_096 import (
    ConventionalCommit,
    next_bump,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")
        self.assertFalse(c.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: Add thing").type, "feat")

    def test_body_and_footers_are_split(self) -> None:
        msg = "feat: add export\n\nLonger explanation\nover two lines.\n\nRefs: #12\nReviewed-by: Ann"
        c = parse_commit(msg)
        self.assertEqual(c.body, "Longer explanation\nover two lines.")
        self.assertEqual(c.footers, (("Refs", "#12"), ("Reviewed-by", "Ann")))
        self.assertFalse(c.breaking)

    def test_crlf_messages_parse_like_lf(self) -> None:
        c = parse_commit("fix: a\r\n\r\nRefs: #1\r\n")
        self.assertEqual(c.subject, "a")
        self.assertEqual(c.footers, (("Refs", "#1"),))

    def test_breaking_footer_marks_breaking_with_description(self) -> None:
        c = parse_commit("fix: rework\n\nBREAKING CHANGE: config keys renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config keys renamed")
        self.assertEqual(c.type, "fix")

    def test_breaking_change_hyphen_footer_token(self) -> None:
        c = parse_commit("chore: x\n\nBREAKING-CHANGE: drops py3.8")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "drops py3.8")

    def test_breaking_footer_multiline_continuation(self) -> None:
        c = parse_commit("feat: y\n\nBREAKING CHANGE: first line\n  second line")
        self.assertEqual(c.breaking_description, "first line\nsecond line")

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("feat!: remove legacy api")
        self.assertTrue(c.breaking)
        self.assertIsNone(c.breaking_description)
        self.assertEqual(c.type, "feat")

    def test_footer_text_in_body_without_blank_line_is_not_footer(self) -> None:
        c = parse_commit("fix: a\nBREAKING CHANGE: not a footer")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, ())

    def test_scoped_commit(self) -> None:
        c = parse_commit("feat(parser): support footers")
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "support footers")

    def test_scoped_breaking_commit(self) -> None:
        c = parse_commit("fix(api)!: change return type")
        self.assertEqual(c.scope, "api")
        self.assertTrue(c.breaking)

    def test_empty_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("feat(): z").scope)

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Merge branch 'main'\n\nsome body")
        self.assertIsInstance(c, ConventionalCommit)
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Merge branch 'main'")

    def test_non_conventional_with_breaking_footer_is_not_breaking(self) -> None:
        c = parse_commit("just words\n\nBREAKING CHANGE: nope")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_non_conventional_is_ignored_for_bumps(self) -> None:
        self.assertIsNone(next_bump(["update stuff", "WIP"]))

    def test_empty_message_is_non_conventional(self) -> None:
        c = parse_commit("")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_parse_version_accepts_v_prefix(self) -> None:
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))

    def test_parse_version_rejects_invalid(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2")
        with self.assertRaises(ValueError):
            parse_version("1.2.3-rc1")

    def test_patch_bump_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "perf: b"]), "1.2.4")

    def test_minor_bump_for_feat_beats_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_bump_for_breaking_footer(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["feat: a", "fix: b\n\nBREAKING CHANGE: gone"]),
            "2.0.0",
        )

    def test_major_bump_for_bang_on_scoped_commit(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore(core)!: x"]), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "chore: b", "nope"]), "1.2.3")
        self.assertIsNone(next_bump(["docs: a"]))

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("0.4.1", []), "0.4.1")

    def test_v_prefixed_base_returns_plain_version(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_zero_x_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: remove thing"]), "0.3.0")
        self.assertEqual(next_version("0.2.3", ["fix: a\n\nBREAKING CHANGE: x"]), "0.3.0")

    def test_zero_x_feat_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: add"]), "0.2.4")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a"]), "0.2.4")

    def test_zero_x_breaking_and_feat_together_bump_minor_once(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: a", "fix!: b", "fix: c"]), "0.3.0")

    def test_zero_x_bump_from_zero_zero(self) -> None:
        self.assertEqual(next_version("0.0.0", ["feat!: first"]), "0.1.0")

    def test_one_x_feat_still_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a"]), "1.3.0")

    def test_bump_is_independent_of_commit_order(self) -> None:
        a = ["fix: a", "feat: b", "chore: c"]
        self.assertEqual(next_version("1.0.0", a), next_version("1.0.0", list(reversed(a))))


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "docs: readme",
            "fix: bug",
            "feat: thing",
            "feat!: removed",
            "random message",
        ]
        out = render_release_notes("2.0.0", commits, date="2024-05-01")
        self.assertTrue(out.startswith("## [2.0.0] - 2024-05-01\n"))
        order = [
            out.index("### Breaking Changes"),
            out.index("### Features"),
            out.index("### Bug Fixes"),
            out.index("### Other Changes"),
        ]
        self.assertEqual(order, sorted(order))
        self.assertIn("- removed", out)
        self.assertIn("- thing", out)
        self.assertIn("- bug", out)
        self.assertIn("- readme", out)
        self.assertIn("- random message", out)

    def test_each_commit_appears_once(self) -> None:
        out = render_release_notes("1.1.0", ["feat!: both", "feat: plain"])
        self.assertEqual(out.count("both"), 1)

    def test_scope_and_breaking_description_rendered(self) -> None:
        out = render_release_notes(
            "2.0.0", ["fix(auth): token\n\nBREAKING CHANGE: tokens expire"]
        )
        self.assertIn("### Breaking Changes", out)
        self.assertIn("- **auth:** token (tokens expire)", out)

    def test_empty_sections_are_omitted(self) -> None:
        out = render_release_notes("1.0.1", ["fix: only"])
        self.assertNotIn("### Features", out)
        self.assertNotIn("### Breaking Changes", out)
        self.assertIn("### Bug Fixes", out)

    def test_no_commits_renders_placeholder(self) -> None:
        out = render_release_notes("0.1.0", [])
        self.assertEqual(out, "## [0.1.0]\n\n_No notable changes._\n")

    def test_deterministic_output(self) -> None:
        commits = ["feat: a", "fix: b", "chore: c"]
        self.assertEqual(render_release_notes("1.0.0", commits), render_release_notes("1.0.0", commits))

    def test_no_date_omits_date_suffix(self) -> None:
        self.assertTrue(render_release_notes("1.0.0", ["fix: a"]).startswith("## [1.0.0]\n"))


if __name__ == "__main__":
    unittest.main()
