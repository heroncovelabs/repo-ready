import unittest

from repo_ready.changelog_builder_d25o4_156 import (
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    parse_version,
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
        self.assertEqual(c.breaking_notes, ())

    def test_type_is_lowercased_and_scope_optional(self) -> None:
        c = parse_commit("FIX: handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("refactor(core)!: drop legacy loader")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "core")
        self.assertEqual(c.breaking_notes, ())

    def test_breaking_change_footer_marks_breaking_and_keeps_text(self) -> None:
        msg = "feat: new config\n\nSome body.\n\nBREAKING CHANGE: config keys renamed\n  to snake_case"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.breaking_notes, ("config keys renamed to snake_case",))
        self.assertEqual(c.body, "Some body.\n\nBREAKING CHANGE: config keys renamed\n  to snake_case")

    def test_hyphenated_breaking_change_footer(self) -> None:
        c = parse_commit("fix: thing\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("output format changed",))

    def test_bare_breaking_footer_still_breaking(self) -> None:
        c = parse_commit("fix: thing\n\nBREAKING CHANGE:")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ())

    def test_breaking_change_in_header_position_is_not_a_footer(self) -> None:
        # A BREAKING CHANGE line can only appear after the header; the header
        # itself must not be mistaken for a footer.
        c = parse_commit("BREAKING CHANGE: nope")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme\n\nmore detail")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.subject)
        self.assertFalse(c.breaking)
        self.assertEqual(c.summary, "Update the readme")

    def test_empty_scope_or_subject_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): nothing").conventional)
        self.assertFalse(parse_commit("feat:").conventional)
        self.assertFalse(parse_commit("feat:   ").conventional)

    def test_crlf_messages_parse(self) -> None:
        c = parse_commit("feat(x): y\r\n\r\nBREAKING CHANGE: z\r\n")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("z",))


class TestParseVersion(unittest.TestCase):
    def test_valid_and_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))

    def test_invalid_rejected(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "a.b.c"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)


class TestNextVersion(unittest.TestCase):
    def test_breaking_bumps_major_from_1x(self) -> None:
        commits = [parse_commit("feat!: x"), parse_commit("fix: y")]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_breaking_footer_bumps_major_from_1x(self) -> None:
        commits = [parse_commit("fix: x\n\nBREAKING CHANGE: gone")]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_feat_bumps_minor_from_1x(self) -> None:
        commits = [parse_commit("feat(ui): x"), parse_commit("fix: y")]
        self.assertEqual(next_version("1.4.2", commits), "1.5.0")

    def test_fix_bumps_patch_from_1x(self) -> None:
        self.assertEqual(next_version("1.4.2", [parse_commit("fix: y")]), "1.4.3")

    def test_zero_x_breaking_bumps_minor_and_resets_patch(self) -> None:
        commits = [parse_commit("feat!: x")]
        self.assertEqual(next_version("0.3.7", commits), "0.4.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        commits = [parse_commit("fix: x\n\nBREAKING CHANGE: gone")]
        self.assertEqual(next_version("0.3.7", commits), "0.4.0")

    def test_zero_x_feat_bumps_patch_not_minor(self) -> None:
        commits = [parse_commit("feat: x"), parse_commit("fix: y")]
        self.assertEqual(next_version("0.3.7", commits), "0.3.8")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.3.7", [parse_commit("fix: y")]), "0.3.8")

    def test_breaking_from_zero_zero_is_minor(self) -> None:
        self.assertEqual(next_version("0.0.0", [parse_commit("feat!: x")]), "0.1.0")

    def test_no_releasable_commits_returns_none(self) -> None:
        commits = [parse_commit("docs: x"), parse_commit("chore: y")]
        self.assertIsNone(next_version("1.0.0", commits))
        self.assertIsNone(determine_bump((1, 0, 0), commits))

    def test_non_conventional_commits_do_not_bump(self) -> None:
        commits = [parse_commit("Did some stuff"), parse_commit("Another one")]
        self.assertIsNone(next_version("0.9.0", commits))

    def test_non_conventional_does_not_hide_real_bump(self) -> None:
        commits = [parse_commit("Did some stuff"), parse_commit("feat: real")]
        self.assertEqual(next_version("1.0.0", commits), "1.1.0")

    def test_order_of_commits_does_not_matter(self) -> None:
        a = [parse_commit("fix: a"), parse_commit("feat!: b")]
        self.assertEqual(next_version("1.0.0", a), next_version("1.0.0", list(reversed(a))))


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_in_order_and_deterministic(self) -> None:
        commits = [
            parse_commit("docs: readme"),
            parse_commit("fix(parser): trim whitespace"),
            parse_commit("feat: add thing"),
            parse_commit("Random message"),
            parse_commit("feat(api)!: remove v1"),
            parse_commit("fix: edge\n\nBREAKING CHANGE: old flag removed"),
        ]
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove v1\n"
            "- edge\n"
            "  - old flag removed\n"
            "\n"
            "### Features\n"
            "\n"
            "- add thing\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **parser:** trim whitespace\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Random message\n"
            "- readme\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)
        self.assertEqual(render_release_notes("2.0.0", list(reversed(commits))), expected)

    def test_breaking_feat_listed_only_once(self) -> None:
        md = render_release_notes("2.0.0", [parse_commit("feat!: x")])
        self.assertEqual(md.count("- x"), 1)
        self.assertNotIn("### Features", md)

    def test_empty_sections_omitted_and_date_optional(self) -> None:
        md = render_release_notes("0.2.1", [parse_commit("fix: z")], release_date="2024-05-01")
        self.assertEqual(md, "## [0.2.1] - 2024-05-01\n\n### Fixes\n\n- z\n")

    def test_entries_sorted_within_section(self) -> None:
        md = render_release_notes("1.0.1", [parse_commit("fix: b"), parse_commit("fix(a): z"), parse_commit("fix: a")])
        self.assertEqual(md, "## [1.0.1]\n\n### Fixes\n\n- **a:** z\n- a\n- b\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release_zero_x(self) -> None:
        r = build_release("0.5.0", [parse_commit("feat!: drop x"), parse_commit("fix: y")], release_date="2024-01-02")
        self.assertEqual(r.version, "0.6.0")
        self.assertEqual(r.bump, "minor")
        self.assertTrue(r.markdown.startswith("## [0.6.0] - 2024-01-02\n"))

    def test_build_release_patch_bump_for_zero_x_feat(self) -> None:
        r = build_release("0.5.0", [parse_commit("feat: x")])
        self.assertEqual((r.version, r.bump), ("0.5.1", "patch"))

    def test_build_release_without_releasable_commits_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_release("1.0.0", [parse_commit("docs: x")])

    def test_invalid_release_date_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_release("1.0.0", [parse_commit("fix: x")], release_date="2024-13-01")


if __name__ == "__main__":
    unittest.main()
