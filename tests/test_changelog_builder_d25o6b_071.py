import unittest

from repo_ready.changelog_builder_d25o6b_071 import (
    next_version,
    parse_commit,
    parse_version,
    render_changelog,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add login")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.breaking_descriptions, ())

    def test_scope_and_type_is_lowercased(self) -> None:
        commit = parse_commit("Fix(api): handle nulls")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "handle nulls")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("feat(core)!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertEqual(commit.breaking_descriptions, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(auth): switch tokens\n"
            "\n"
            "Body text here.\n"
            "\n"
            "BREAKING CHANGE: tokens are now opaque\n"
            "BREAKING-CHANGE: old clients must re-login"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_descriptions,
            ("tokens are now opaque", "old clients must re-login"),
        )
        self.assertEqual(commit.body.splitlines()[0], "Body text here.")

    def test_breaking_footer_without_bang_on_fix(self) -> None:
        commit = parse_commit("fix: rename flag\n\nBREAKING CHANGE: --old removed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.type, "fix")

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Merged the thing\n\nmore detail")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Merged the thing")
        self.assertEqual(commit.body, "more detail")
        self.assertFalse(commit.breaking)

    def test_missing_subject_is_non_conventional(self) -> None:
        commit = parse_commit("feat:   ")
        self.assertFalse(commit.conventional)

    def test_empty_and_non_string_inputs(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("")
        with self.assertRaises(ValueError):
            parse_commit("   \n  ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestParseVersion(unittest.TestCase):
    def test_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_invalid_versions(self) -> None:
        for bad in ("1.2", "1.2.3.4", "01.0.0", "a.b.c", "", "1.2.3-rc.1"):
            with self.subTest(version=bad), self.assertRaises(ValueError):
                parse_version(bad)
        with self.assertRaises(TypeError):
            parse_version(3)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["feat: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_scoped_commits_bump_like_unscoped(self) -> None:
        self.assertEqual(next_version("2.0.0", ["feat(ui): button"]), "2.1.0")
        self.assertEqual(next_version("2.0.0", ["fix(db): index"]), "2.0.1")

    def test_non_bumping_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertEqual(
            next_version("1.2.3", ["docs: readme", "chore: deps", "random text"]),
            "1.2.3",
        )

    def test_leading_v_is_normalized(self) -> None:
        self.assertEqual(next_version("v1.2.3", []), "1.2.3")
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: remove api"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_pre_1_0_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(cli): new flag"]), "0.5.0")

    def test_pre_1_0_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: crash"]), "0.4.3")

    def test_pre_1_0_never_reaches_1_0_on_breaking(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: x"]), "0.10.0")

    def test_highest_bump_wins(self) -> None:
        self.assertEqual(
            next_version("0.4.2", ["fix: a", "feat: b", "fix: c"]), "0.5.0"
        )

    def test_malformed_inputs(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])
        with self.assertRaises(ValueError):
            next_version("1.2.3", ["fix: a", ""])
        with self.assertRaises(TypeError):
            next_version("1.2.3", "fix: a")  # type: ignore[arg-type]


class TestRenderChangelog(unittest.TestCase):
    def test_grouped_order(self) -> None:
        commits = [
            "docs: update readme",
            "fix: crash on start",
            "feat(api): add search",
            "feat!: drop v1 endpoints",
            "chore: bump deps",
            "fix(db): index",
        ]
        expected = (
            "## [1.3.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop v1 endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api**: add search\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash on start\n"
            "- **db**: index\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- update readme\n"
            "- bump deps\n"
        )
        self.assertEqual(render_changelog("1.3.0", commits), expected)

    def test_breaking_footer_descriptions_are_listed(self) -> None:
        commits = ["feat(auth): tokens\n\nBREAKING CHANGE: opaque tokens"]
        text = render_changelog("v2.0.0", commits)
        self.assertEqual(
            text,
            "## [2.0.0]\n\n### Breaking Changes\n\n"
            "- **auth**: opaque tokens\n",
        )

    def test_non_conventional_goes_to_other(self) -> None:
        text = render_changelog("0.1.0", ["Initial import"])
        self.assertEqual(
            text, "## [0.1.0]\n\n### Other Changes\n\n- Initial import\n"
        )

    def test_empty_commit_list(self) -> None:
        self.assertEqual(render_changelog("0.0.1", []), "## [0.0.1]\n\n_No changes._\n")

    def test_rendering_is_deterministic(self) -> None:
        commits = ["fix: a", "feat: b"]
        self.assertEqual(
            render_changelog("1.0.0", commits), render_changelog("1.0.0", commits)
        )

    def test_malformed_inputs(self) -> None:
        with self.assertRaises(ValueError):
            render_changelog("1.0", [])
        with self.assertRaises(ValueError):
            render_changelog("1.0.0", ["   "])
        with self.assertRaises(TypeError):
            render_changelog("1.0.0", None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
