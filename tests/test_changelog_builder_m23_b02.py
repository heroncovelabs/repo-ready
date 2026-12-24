import unittest

from repo_ready.changelog_builder_m23_b02 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    parse_commits,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        c = parse_commit("feat: add export")
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add export")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)
        self.assertTrue(c.conventional)

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("fix(api): handle nulls")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.subject, "handle nulls")

    def test_scope_whitespace_is_stripped(self) -> None:
        self.assertEqual(parse_commit("feat( api ): x").scope, "api")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(core)!: drop python 3.8")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "core")
        self.assertIsNone(c.breaking_description)

    def test_breaking_change_footer(self) -> None:
        msg = "feat: new config\n\nLonger body.\n\nBREAKING CHANGE: config keys renamed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config keys renamed")
        self.assertEqual(c.subject, "new config")

    def test_breaking_hyphen_footer_and_continuation(self) -> None:
        msg = "fix: x\n\nBREAKING-CHANGE: first line\nsecond line\n\nReviewed-by: me"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "first line second line")

    def test_footer_without_description_is_breaking(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING CHANGE:")
        self.assertTrue(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_breaking_footer_on_non_conventional_message(self) -> None:
        c = parse_commit("Rework things\n\nBREAKING CHANGE: gone")
        self.assertFalse(c.conventional)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "gone")

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Merge branch 'main'\n\nbody text")
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Merge branch 'main'")
        self.assertFalse(c.breaking)
        self.assertFalse(c.conventional)
        self.assertEqual(c.body, "body text")

    def test_malformed_headers_are_non_conventional(self) -> None:
        for msg in ["feat:missing space", "feat(): empty scope", "feat: ", "fix(a: x", ": x"]:
            with self.subTest(msg=msg):
                self.assertFalse(parse_commit(msg).conventional)

    def test_crlf_and_surrounding_whitespace(self) -> None:
        c = parse_commit("  fix: crlf\r\n\r\nBREAKING CHANGE: yes\r\n")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.subject, "crlf")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "yes")

    def test_raw_keeps_normalised_text(self) -> None:
        self.assertEqual(parse_commit("fix: a\r\n").raw, "fix: a")

    def test_empty_message_raises(self) -> None:
        for msg in ["", "   \n\t"]:
            with self.subTest(msg=repr(msg)):
                with self.assertRaises(ValueError):
                    parse_commit(msg)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_parse_commits_keeps_order_and_passes_through_objects(self) -> None:
        existing = ConventionalCommit("docs", None, "readme")
        result = parse_commits(["fix: a", existing])
        self.assertEqual([c.type for c in result], ["fix", "docs"])
        self.assertIs(result[1], existing)

    def test_parse_commits_rejects_plain_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commits("fix: a")


class TestParseVersion(unittest.TestCase):
    def test_plain_and_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))

    def test_invalid_versions(self) -> None:
        for v in ["1.2", "1.2.3.4", "01.2.3", "1.2.3-rc.1", "a.b.c", ""]:
            with self.subTest(v=v):
                with self.assertRaises(ValueError):
                    parse_version(v)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(1)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(api): a", "fix: b"]), "1.3.0")

    def test_breaking_bang_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: a", "feat: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        msg = "fix: a\n\nBREAKING CHANGE: removed flag"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_scoped_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("3.4.5", ["refactor(db)!: move"]), "4.0.0")

    def test_other_types_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: a", "docs: b"]), "1.2.3")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Update stuff"]), "1.2.3")

    def test_empty_commit_list(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefix_is_dropped(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat!: x"]), "0.5.0")
        self.assertEqual(next_version("0.4.7", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_zero_x_feat_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat(api): x"]), "0.4.8")
        self.assertEqual(next_version("0.4.7", ["fix: x"]), "0.4.8")

    def test_zero_x_breaking_wins_over_feat(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat: a", "feat!: b"]), "0.5.0")

    def test_zero_zero_rules(self) -> None:
        self.assertEqual(next_version("0.0.0", ["feat: a"]), "0.0.1")
        self.assertEqual(next_version("0.0.0", ["feat!: a"]), "0.1.0")

    def test_zero_x_without_bump_keeps_version(self) -> None:
        self.assertEqual(next_version("0.4.7", ["chore: a"]), "0.4.7")

    def test_one_point_zero_breaking_goes_to_two(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: a"]), "2.0.0")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])

    def test_commit_string_instead_of_list_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", "fix: a")  # type: ignore[arg-type]

    def test_empty_message_in_list_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2.3", ["fix: a", ""])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        commits = [
            "fix: small bug",
            "docs: readme",
            "feat(cli): new flag",
            "feat!: drop old api",
            "Random commit",
            "fix(io): flush buffers",
        ]
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- drop old api\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** new flag\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- small bug\n"
            "- **io:** flush buffers\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- readme\n"
            "- Random commit\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_breaking_description_is_listed(self) -> None:
        out = render_release_notes(
            "v3.0.0", ["fix(api): x\n\nBREAKING CHANGE: field renamed"]
        )
        self.assertEqual(
            out,
            "## 3.0.0\n\n### Breaking changes\n\n- **api:** x\n  - field renamed\n",
        )

    def test_empty_release(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", []),
            "## 0.1.0\n\n_No notable changes._\n",
        )

    def test_deterministic(self) -> None:
        commits = ["feat: a", "fix: b", "chore: c"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", list(commits)),
        )

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("nope", ["fix: a"])


if __name__ == "__main__":
    unittest.main()
