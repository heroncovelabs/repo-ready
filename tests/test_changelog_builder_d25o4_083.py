import unittest

from repo_ready.changelog_builder_d25o4_083 import (
    compute_bump,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        c = parse_commit("feat: add parser")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add parser")
        self.assertFalse(c.breaking)

    def test_scoped_commit(self) -> None:
        c = parse_commit("fix(api): handle empty body")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.subject, "handle empty body")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("refactor(core)!: drop legacy loader")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "core")
        self.assertEqual(c.type, "refactor")

    def test_breaking_change_footer(self) -> None:
        msg = "feat(cli): new flags\n\nSome body text.\n\nBREAKING CHANGE: --old removed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.type, "feat")
        self.assertIn("Some body text.", c.body)

    def test_breaking_hyphen_footer(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: config key renamed")
        self.assertTrue(c.breaking)

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        c = parse_commit("fix: x\n\nbreaking change: maybe")
        self.assertFalse(c.breaking)

    def test_empty_scope_is_none(self) -> None:
        c = parse_commit("docs(): fix typo")
        self.assertIsNone(c.scope)
        self.assertTrue(c.conventional)

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme\n\nmore detail")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)

    def test_missing_subject_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:").conventional)

    def test_missing_space_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_non_conventional_with_breaking_footer_is_breaking(self) -> None:
        c = parse_commit("misc change\n\nBREAKING CHANGE: api gone")
        self.assertFalse(c.conventional)
        self.assertTrue(c.breaking)

    def test_crlf_normalised(self) -> None:
        c = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b")
        self.assertEqual(c.subject, "a")
        self.assertTrue(c.breaking)


class TestParseVersion(unittest.TestCase):
    def test_accepts_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_invalid(self) -> None:
        for bad in ["1.2", "1.2.3.4", "01.2.3", "a.b.c", "", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_version(bad)  # type: ignore[arg-type]


class TestComputeBump(unittest.TestCase):
    def test_no_commits(self) -> None:
        self.assertIsNone(compute_bump([]))

    def test_fix_is_patch(self) -> None:
        self.assertEqual(compute_bump(["fix: a"]), "patch")

    def test_feat_is_minor(self) -> None:
        self.assertEqual(compute_bump(["fix: a", "feat(x): b"]), "minor")

    def test_breaking_is_major(self) -> None:
        self.assertEqual(compute_bump(["feat: a", "fix!: b"]), "major")

    def test_breaking_footer_is_major(self) -> None:
        self.assertEqual(compute_bump(["fix: a\n\nBREAKING CHANGE: x"]), "major")

    def test_other_types_do_not_bump(self) -> None:
        self.assertIsNone(compute_bump(["docs: a", "chore(ci): b", "random text"]))

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(compute_bump([parse_commit("feat: a")]), "minor")


class TestNextVersion(unittest.TestCase):
    def test_major_bump(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat!: drop x"]), "2.0.0")

    def test_minor_bump_resets_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat(api): y", "fix: z"]), "1.5.0")

    def test_patch_bump(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix(api): y"]), "1.4.3")

    def test_no_releasable_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.4.2", ["docs: x", "wip"]), "1.4.2")

    def test_v_prefixed_base(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("one", ["fix: a"])

    def test_deterministic_regardless_of_order(self) -> None:
        commits = ["fix: a", "feat: b", "chore: c"]
        self.assertEqual(
            next_version("2.3.4", commits),
            next_version("2.3.4", list(reversed(commits))),
        )


class TestPreOneRules(unittest.TestCase):
    def test_breaking_on_zero_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat!: x"]), "0.5.0")

    def test_breaking_footer_on_zero_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.7", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_feat_on_zero_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat: a"]), "0.5.0")

    def test_fix_on_zero_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.7", ["fix: a"]), "0.4.8")

    def test_no_change_on_zero(self) -> None:
        self.assertEqual(next_version("0.4.7", ["ci: a"]), "0.4.7")

    def test_compute_bump_downgrades_major_only_for_zero(self) -> None:
        self.assertEqual(compute_bump(["feat!: a"], base_major=0), "minor")
        self.assertEqual(compute_bump(["feat!: a"], base_major=1), "major")

    def test_one_dot_zero_breaking_is_major(self) -> None:
        self.assertEqual(next_version("1.0.0", ["fix!: a"]), "2.0.0")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_ordered(self) -> None:
        commits = [
            "docs: readme",
            "fix(io): trim",
            "feat: new thing",
            "chore: bump deps",
            "feat!: removed flag",
        ]
        out = render_release_notes("2.0.0", commits)
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- removed flag\n"
            "\n"
            "### Features\n"
            "\n"
            "- new thing\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **io:** trim\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- readme\n"
            "- bump deps\n"
        )
        self.assertEqual(out, expected)

    def test_breaking_commit_not_repeated_in_type_section(self) -> None:
        out = render_release_notes("2.0.0", ["feat!: gone"])
        self.assertEqual(out.count("gone"), 1)
        self.assertNotIn("### Features", out)

    def test_breaking_footer_listed_as_breaking(self) -> None:
        out = render_release_notes("1.1.0", ["fix(db): y\n\nBREAKING CHANGE: schema"])
        self.assertIn("### Breaking Changes", out)
        self.assertIn("- **db:** y", out)

    def test_non_conventional_goes_to_other(self) -> None:
        out = render_release_notes("1.0.1", ["Tweak things"])
        self.assertIn("### Other Changes\n\n- Tweak things\n", out)

    def test_date_optional(self) -> None:
        self.assertTrue(render_release_notes("1.0.0", ["fix: a"], date="2024-01-02")
                        .startswith("## 1.0.0 (2024-01-02)\n"))
        self.assertTrue(render_release_notes("1.0.0", ["fix: a"]).startswith("## 1.0.0\n"))

    def test_empty_release(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n")

    def test_deterministic_output(self) -> None:
        commits = ["feat: a", "fix: b"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", list(commits)),
        )


if __name__ == "__main__":
    unittest.main()
