import unittest

from repo_ready.changelog_builder_d25o6b_032 import (
    build_release,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        c = parse_commit("feat(Parser): add footer support")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "add footer support")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, ())

    def test_type_without_scope(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")

    def test_breaking_bang_marker(self) -> None:
        c = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.breaking_descriptions, ())

    def test_breaking_change_footer(self) -> None:
        msg = "feat: new config\n\nlonger body text\n\nBREAKING CHANGE: config keys renamed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_descriptions, ("config keys renamed",))
        self.assertEqual(c.body, "longer body text")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "config keys renamed"),))

    def test_breaking_change_footer_hyphen_and_continuation(self) -> None:
        msg = "fix: x\n\nBREAKING-CHANGE: first line\nsecond line\nReviewed-by: Z"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_descriptions, ("first line\nsecond line",))
        self.assertEqual(
            c.footers,
            (("BREAKING CHANGE", "first line\nsecond line"), ("Reviewed-by", "Z")),
        )

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        msg = "fix: x\n\nBREAKING CHANGE: mentioned mid-body\n\nSome closing paragraph."
        c = parse_commit(msg)
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_descriptions, ())

    def test_crlf_and_type_case_normalised(self) -> None:
        c = parse_commit("FEAT(UI): new button\r\n\r\nBREAKING CHANGE: gone")
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "ui")
        self.assertTrue(c.breaking)

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Merge branch 'main' into dev\n\nmore detail")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Merge branch 'main' into dev")
        self.assertEqual(c.body, "more detail")

    def test_missing_space_or_empty_subject_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)
        self.assertFalse(parse_commit("feat: ").conventional)
        self.assertFalse(parse_commit("").conventional)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_parse_commits_preserves_order(self) -> None:
        parsed = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in parsed], ["fix", "feat"])


class TestNextVersion(unittest.TestCase):
    def test_patch_from_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_from_feat_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_from_breaking_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")

    def test_major_from_breaking_footer(self) -> None:
        msg = "chore: x\n\nBREAKING CHANGE: removed y"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_non_releasable_commits_keep_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Merge x"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_v_prefix_and_parsed_commits(self) -> None:
        self.assertEqual(next_version("v1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version_rejected(self) -> None:
        for bad in ["1.2", "1.2.3-rc.1", "a.b.c", "01.2.3"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])

    def test_pre_1_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: b"]), "0.3.0")
        self.assertEqual(next_version("0.2.3", ["fix: a\n\nBREAKING CHANGE: z"]), "0.3.0")

    def test_pre_1_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat(core): add thing"]), "0.2.4")

    def test_pre_1_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a"]), "0.2.4")

    def test_pre_1_breaking_with_feature_is_single_minor_bump(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: a", "feat!: b"]), "0.3.0")

    def test_pre_1_no_release_keeps_base(self) -> None:
        self.assertEqual(next_version("0.2.3", ["ci: x"]), "0.2.3")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_in_fixed_order(self) -> None:
        commits = [
            "chore: tidy",
            "fix: bug one",
            "feat: feature one",
            "feat(api)!: breaking one",
            "Random commit",
        ]
        md = render_release_notes("1.0.0", commits, date="2024-01-02")
        expected = (
            "## [1.0.0] - 2024-01-02\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** breaking one\n"
            "\n"
            "### Features\n"
            "\n"
            "- feature one\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- bug one\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n"
            "- Random commit\n"
        )
        self.assertEqual(md, expected)

    def test_breaking_footer_listed_under_breaking_only(self) -> None:
        md = render_release_notes("2.0.0", ["feat: a\n\nBREAKING CHANGE: b"])
        self.assertIn("### Breaking Changes\n\n- a\n", md)
        self.assertNotIn("### Features", md)

    def test_scoped_bullets(self) -> None:
        md = render_release_notes("0.1.1", ["fix(cli): crash"])
        self.assertIn("- **cli:** crash", md)

    def test_non_conventional_goes_to_other(self) -> None:
        md = render_release_notes("0.1.1", ["update readme"])
        self.assertIn("### Other Changes\n\n- update readme\n", md)
        self.assertNotIn("### Bug Fixes", md)

    def test_empty_sections_omitted_and_no_date(self) -> None:
        md = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(md, "## [1.0.1]\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes_placeholder(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## [1.0.0]\n\nNo changes.\n")

    def test_output_is_deterministic(self) -> None:
        commits = ["fix: b", "feat: a", "x y"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", list(commits)),
        )

    def test_invalid_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("latest", ["fix: a"])


class TestBuildRelease(unittest.TestCase):
    def test_combines_version_and_notes(self) -> None:
        rel = build_release("0.4.2", ["feat(core): new", "fix: old"], date="2024-05-06")
        self.assertEqual(rel.version, "0.4.3")
        self.assertEqual(
            rel.markdown,
            "## [0.4.3] - 2024-05-06\n\n### Features\n\n- **core:** new\n\n"
            "### Bug Fixes\n\n- old\n",
        )


if __name__ == "__main__":
    unittest.main()
