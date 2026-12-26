import unittest

from repo_ready.changelog_builder_d26o8b_056 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    parse_commits,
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
        self.assertEqual(c.footers, ())

    def test_scope_is_parsed(self):
        c = parse_commit("fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle empty input")

    def test_type_is_lowercased(self):
        self.assertEqual(parse_commit("Feat: x").type, "feat")

    def test_bang_marks_breaking(self):
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.subject, "drop v1 endpoints")

    def test_breaking_change_footer(self):
        msg = "feat: new auth\n\nBody text here.\n\nBREAKING CHANGE: tokens changed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.body, "Body text here.")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "tokens changed"),))

    def test_breaking_hyphen_footer_and_hash_separator(self):
        c = parse_commit("fix: x\n\nBREAKING-CHANGE #: renamed flag")
        self.assertTrue(c.breaking)
        self.assertEqual(c.footers[0][0], "BREAKING-CHANGE")

    def test_non_breaking_footer_is_kept(self):
        c = parse_commit("fix: x\n\nRefs: 123")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Refs", "123"),))

    def test_footer_continuation_lines(self):
        c = parse_commit("feat: x\n\nBREAKING CHANGE: first line\nsecond line")
        self.assertTrue(c.breaking)
        self.assertEqual(c.footers, (("BREAKING CHANGE", "first line\nsecond line"),))

    def test_lowercase_breaking_change_is_not_a_footer(self):
        c = parse_commit("feat: x\n\nbreaking change: nope")
        self.assertFalse(c.breaking)

    def test_non_conventional_commit(self):
        c = parse_commit("Update readme\n\nmore words")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Update readme")
        self.assertEqual(c.body, "more words")

    def test_empty_scope_is_not_conventional(self):
        self.assertFalse(parse_commit("fix(): x").conventional)

    def test_missing_space_after_colon_is_not_conventional(self):
        self.assertFalse(parse_commit("feat:x").conventional)

    def test_crlf_and_surrounding_whitespace(self):
        c = parse_commit("\r\n  feat(ui): button\r\n\r\nBREAKING CHANGE: y\r\n")
        self.assertEqual(c.subject, "button")
        self.assertTrue(c.breaking)

    def test_non_string_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_empty_message_raises_value_error(self):
        for msg in ("", "   \n  "):
            with self.subTest(msg=msg):
                with self.assertRaises(ValueError):
                    parse_commit(msg)

    def test_parse_commits_preserves_order(self):
        result = parse_commits(["fix: a", "not conventional", "feat: b"])
        self.assertEqual([c.subject for c in result], ["a", "not conventional", "b"])
        self.assertIsInstance(result[0], ConventionalCommit)


class NextVersionTests(unittest.TestCase):
    def test_patch_from_fix(self):
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_minor_from_feat(self):
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_from_breaking_footer(self):
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_major_from_bang(self):
        self.assertEqual(next_version("1.2.3", ["chore!: drop py3.8"]), "2.0.0")

    def test_scoped_commit_bumps(self):
        self.assertEqual(next_version("1.2.3", ["feat(core): y"]), "1.3.0")

    def test_no_release_worthy_commits_returns_base(self):
        self.assertEqual(
            next_version("1.2.3", ["docs: x", "chore: y", "random text"]), "1.2.3"
        )

    def test_empty_commit_list_returns_base(self):
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_parsed_commits(self):
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: x")]), "1.1.0")

    def test_leading_v_accepted_and_dropped(self):
        self.assertEqual(next_version("v1.0.0", ["fix: x"]), "1.0.1")

    def test_zero_x_breaking_bumps_minor(self):
        self.assertEqual(
            next_version("0.4.2", ["feat!: x"]), "0.5.0"
        )
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_zero_x_feat_bumps_minor(self):
        self.assertEqual(next_version("0.4.2", ["feat: x", "fix: y"]), "0.5.0")

    def test_zero_x_fix_bumps_patch(self):
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_zero_zero_breaking_bumps_minor(self):
        self.assertEqual(next_version("0.0.3", ["feat!: x"]), "0.1.0")

    def test_zero_x_no_commits_unchanged(self):
        self.assertEqual(next_version("0.4.2", ["docs: x"]), "0.4.2")

    def test_invalid_base_raises(self):
        for base in ("1.2", "a.b.c", "1.2.3-rc1", "01.2.3", "", "1.2.3.4"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: x"])

    def test_non_string_base_raises_type_error(self):
        with self.assertRaises(TypeError):
            next_version(None, [])  # type: ignore[arg-type]


class RenderReleaseNotesTests(unittest.TestCase):
    def test_sections_are_ordered(self):
        commits = [
            "fix: bug one",
            "docs: readme",
            "feat(cli): new flag",
            "feat!: remove old api",
            "Plain message",
        ]
        out = render_release_notes("2.0.0", commits, date="2026-01-02")
        expected = (
            "## [2.0.0] - 2026-01-02\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- remove old api\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** new flag\n"
            "\n"
            "### Bug fixes\n"
            "\n"
            "- bug one\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- readme\n"
            "- Plain message\n"
        )
        self.assertEqual(out, expected)

    def test_breaking_commit_not_repeated_in_features(self):
        out = render_release_notes("1.0.0", ["feat!: x"])
        self.assertEqual(out.count("- x"), 1)
        self.assertNotIn("### Features", out)

    def test_empty_sections_omitted(self):
        out = render_release_notes("1.0.1", ["fix: only"])
        self.assertNotIn("Breaking", out)
        self.assertNotIn("Features", out)
        self.assertNotIn("Other changes", out)
        self.assertIn("### Bug fixes", out)

    def test_no_commits(self):
        out = render_release_notes("0.1.0", [])
        self.assertEqual(out, "## [0.1.0]\n\n_No notable changes._\n")

    def test_no_date_heading(self):
        self.assertTrue(render_release_notes("1.0.0", []).startswith("## [1.0.0]\n"))

    def test_deterministic(self):
        commits = ["fix: a", "feat: b", "chore: c"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", list(commits)),
        )

    def test_invalid_version_raises(self):
        with self.assertRaises(ValueError):
            render_release_notes("nope", [])


if __name__ == "__main__":
    unittest.main()
