import unittest

from repo_ready.changelog_builder_d24e1_002 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader from scratch.\n"
            "\n"
            "Reviewed-by: Alex\n"
            "BREAKING CHANGE: the `extends` key is no longer supported\n"
            "  and must be removed."
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the `extends` key is no longer supported\nand must be removed.",
        )
        self.assertEqual(commit.body, "Rewrites the loader from scratch.")

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tighten validation\n\nBREAKING-CHANGE: rejects nulls")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "rejects nulls")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit(
            "fix: tweak\n\nBREAKING CHANGE: mentioned here\n\nSee the docs for details."
        )
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Update README\n\nMore words.")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update README")
        self.assertEqual(commit.body, "More words.")

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:no space").conventional)
        self.assertFalse(parse_commit("fix(): empty scope").conventional)

    def test_empty_message(self) -> None:
        commit = parse_commit("   \n")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.subject, "")


class TestNextVersion(unittest.TestCase):
    def test_major_bump_for_breaking_change(self) -> None:
        commits = _parse_all("fix: a", "feat!: b")
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_major_bump_for_breaking_footer(self) -> None:
        commits = _parse_all("chore: deps\n\nBREAKING CHANGE: requires Python 3.12")
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_minor_bump_for_feature(self) -> None:
        commits = _parse_all("fix: a", "feat(cli): b")
        self.assertEqual(next_version("1.4.2", commits), "1.5.0")

    def test_patch_bump_for_fix_and_perf(self) -> None:
        self.assertEqual(next_version("1.4.2", _parse_all("fix: a")), "1.4.3")
        self.assertEqual(next_version("1.4.2", _parse_all("perf: a")), "1.4.3")

    def test_no_bump_for_other_changes(self) -> None:
        commits = _parse_all("docs: a", "chore: b", "Merge branch 'main'")
        self.assertEqual(next_version("1.4.2", commits), "1.4.2")
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.7", _parse_all("feat!: b")), "0.4.0")

    def test_pre_1_0_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.3.7", _parse_all("feat: b")), "0.3.8")

    def test_pre_1_0_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.0.1", _parse_all("fix: b")), "0.0.2")

    def test_v_prefix_is_preserved(self) -> None:
        self.assertEqual(next_version("v1.0.0", _parse_all("feat: b")), "v1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_sections_in_fixed_order(self) -> None:
        commits = _parse_all(
            "docs: update guide",
            "fix(io): close file handles",
            "Tidy things up",
            "feat(cli): add --json flag",
            "feat: add plugin hooks",
            "feat(api)!: rename endpoints",
            "chore: deps\n\nBREAKING CHANGE: requires Python 3.12",
        )
        self.assertEqual(
            render_release_notes("2.0.0", commits, date="2026-12-24"),
            "## 2.0.0 - 2026-12-24\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- requires Python 3.12\n"
            "- **api:** rename endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- add plugin hooks\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **io:** close file handles\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Tidy things up\n"
            "- update guide\n",
        )

    def test_output_is_independent_of_commit_order(self) -> None:
        commits = _parse_all("fix: b", "feat: a", "fix(x): c", "chore: d")
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", list(reversed(commits))),
        )

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", _parse_all("fix: a")),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
