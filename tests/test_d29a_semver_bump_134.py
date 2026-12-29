import dataclasses
import unittest

from repo_ready.d29a_semver_bump_134 import (
    BumpLevel,
    BumpResult,
    Commit,
    ParsedCommit,
    SemverBumpError,
    parse_commit_title,
    parse_version,
    semver_bump,
)


class TestPatchMinorMajor(unittest.TestCase):
    def test_fix_is_patch(self) -> None:
        result = semver_bump("1.2.3", ["fix: handle empty input"])
        self.assertEqual(result.version, "1.2.4")
        self.assertIs(result.level, BumpLevel.PATCH)

    def test_perf_is_patch(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["perf: cache lookups"]).version, "1.2.4")

    def test_feat_is_minor_and_resets_patch(self) -> None:
        result = semver_bump("1.2.3", ["feat(api): add endpoint"])
        self.assertEqual(result.version, "1.3.0")
        self.assertIs(result.level, BumpLevel.MINOR)

    def test_bang_is_major_and_resets_minor_and_patch(self) -> None:
        result = semver_bump("1.2.3", ["feat(api)!: drop v1 routes"])
        self.assertEqual(result.version, "2.0.0")
        self.assertIs(result.level, BumpLevel.MAJOR)

    def test_bang_applies_to_any_type(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["docs!: rewrite guide"]).version, "2.0.0")

    def test_breaking_change_footer_in_body_is_major(self) -> None:
        commit = Commit("fix: rename option", "Details.\n\nBREAKING CHANGE: option renamed")
        self.assertEqual(semver_bump("1.2.3", [commit]).version, "2.0.0")

    def test_breaking_hyphen_footer_in_body_is_major(self) -> None:
        commit = Commit("chore: tidy", "BREAKING-CHANGE: removed flag")
        self.assertEqual(semver_bump("1.2.3", [commit]).version, "2.0.0")

    def test_breaking_footer_text_must_be_at_line_start(self) -> None:
        commit = Commit("chore: tidy", "note BREAKING CHANGE: not a footer")
        self.assertIs(semver_bump("1.2.3", [commit]).level, BumpLevel.NONE)

    def test_non_bumping_type_leaves_version_unchanged(self) -> None:
        result = semver_bump("1.2.3", ["docs: typo", "chore: bump deps", "ci: cache"])
        self.assertEqual(result.version, "1.2.3")
        self.assertIs(result.level, BumpLevel.NONE)
        self.assertEqual(result.bumping, ())

    def test_highest_level_wins(self) -> None:
        result = semver_bump("1.2.3", ["fix: a", "feat: b", "fix: c"])
        self.assertEqual(result.version, "1.3.0")
        self.assertIs(result.level, BumpLevel.MINOR)

    def test_major_beats_minor_regardless_of_order(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["feat!: x", "feat: y"]).version, "2.0.0")
        self.assertEqual(semver_bump("1.2.3", ["feat: y", "feat!: x"]).version, "2.0.0")

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["FEAT: loud"]).version, "1.3.0")

    def test_scope_with_spaces_and_dashes_is_accepted(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["fix(web ui-kit): spacing"]).version, "1.2.4")

    def test_result_reports_previous_version(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["fix: a"]).previous, "1.2.3")


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_commit_list_returns_current(self) -> None:
        result = semver_bump("1.2.3", [])
        self.assertEqual(result.version, "1.2.3")
        self.assertIs(result.level, BumpLevel.NONE)
        self.assertEqual(result.bumping, ())
        self.assertEqual(result.ignored, ())

    def test_empty_tuple_is_accepted(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ()).version, "1.2.3")

    def test_zero_version_patch(self) -> None:
        self.assertEqual(semver_bump("0.0.0", ["fix: a"]).version, "0.0.1")

    def test_zero_version_feat_is_minor(self) -> None:
        self.assertEqual(semver_bump("0.0.0", ["feat: a"]).version, "0.1.0")

    def test_huge_components_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(semver_bump(f"{big}.9.9", ["feat!: x"]).version, f"{big + 1}.0.0")
        self.assertEqual(semver_bump(f"0.{big}.0", ["feat: x"]).version, f"0.{big + 1}.0")

    def test_build_metadata_is_dropped_from_result(self) -> None:
        result = semver_bump("1.2.3+build.5", ["fix: a"])
        self.assertEqual(result.version, "1.2.4")
        self.assertEqual(result.previous, "1.2.3")

    def test_unchanged_result_drops_build_metadata(self) -> None:
        self.assertEqual(semver_bump("1.2.3+meta", []).version, "1.2.3")


class TestPrerelease(unittest.TestCase):
    def test_feat_on_prerelease_of_minor_releases_that_minor(self) -> None:
        self.assertEqual(semver_bump("1.2.0-rc.1", ["feat: a"]).version, "1.2.0")

    def test_breaking_on_prerelease_of_major_releases_that_major(self) -> None:
        self.assertEqual(semver_bump("1.0.0-rc.1", ["feat!: a"]).version, "1.0.0")

    def test_breaking_on_prerelease_past_major_bumps_major(self) -> None:
        self.assertEqual(semver_bump("1.2.3-rc.1", ["feat!: a"]).version, "2.0.0")

    def test_breaking_on_prerelease_with_minor_bumps_major(self) -> None:
        self.assertEqual(semver_bump("1.2.0-beta.2", ["fix!: a"]).version, "2.0.0")

    def test_feat_on_prerelease_with_patch_bumps_minor(self) -> None:
        self.assertEqual(semver_bump("1.2.3-rc.1", ["feat: a"]).version, "1.3.0")

    def test_fix_on_prerelease_releases_core(self) -> None:
        self.assertEqual(semver_bump("1.2.3-rc.1", ["fix: a"]).version, "1.2.3")

    def test_prerelease_with_no_releasable_change_is_unchanged(self) -> None:
        self.assertEqual(semver_bump("1.2.3-rc.1", ["docs: a"]).version, "1.2.3-rc.1")

    def test_new_prerelease_of_next_minor(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["feat: a"], prerelease="rc").version, "1.3.0-rc.1")

    def test_new_prerelease_of_next_major(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["fix!: a"], prerelease="beta").version, "2.0.0-beta.1")

    def test_prerelease_counter_increments_same_core_and_identifier(self) -> None:
        result = semver_bump("1.3.0-rc.1", ["fix: a"], prerelease="rc")
        self.assertEqual(result.version, "1.3.0-rc.2")

    def test_prerelease_counter_increments_past_nine(self) -> None:
        self.assertEqual(semver_bump("1.3.0-rc.9", ["fix: a"], prerelease="rc").version, "1.3.0-rc.10")

    def test_prerelease_without_counter_starts_at_one(self) -> None:
        self.assertEqual(semver_bump("1.3.0-rc", ["fix: a"], prerelease="rc").version, "1.3.0-rc.1")

    def test_different_identifier_restarts_counter(self) -> None:
        self.assertEqual(semver_bump("1.3.0-rc.4", ["fix: a"], prerelease="beta").version, "1.3.0-beta.1")

    def test_counter_restarts_when_core_changes(self) -> None:
        self.assertEqual(semver_bump("1.3.0-rc.4", ["feat!: a"], prerelease="rc").version, "2.0.0-rc.1")

    def test_non_numeric_suffix_restarts_counter(self) -> None:
        self.assertEqual(semver_bump("1.3.0-rc.x", ["fix: a"], prerelease="rc").version, "1.3.0-rc.1")

    def test_prerelease_request_without_releasable_change_is_unchanged(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["ci: a"], prerelease="rc").version, "1.2.3")


class TestCommitHandling(unittest.TestCase):
    def test_non_conventional_titles_are_ignored_and_listed_sorted(self) -> None:
        result = semver_bump("1.2.3", ["Merge branch 'x'", "fix: a", "WIP stuff"])
        self.assertEqual(result.version, "1.2.4")
        self.assertEqual(result.ignored, ("Merge branch 'x'", "WIP stuff"))

    def test_bumping_titles_are_listed_sorted(self) -> None:
        result = semver_bump("1.2.3", ["fix: b", "feat: a", "docs: c"])
        self.assertEqual(result.bumping, ("feat: a", "fix: b"))

    def test_output_is_independent_of_commit_order(self) -> None:
        commits = ["fix: b", "Merge x", "feat(a): c", "docs: d"]
        forward = semver_bump("1.2.3", commits)
        backward = semver_bump("1.2.3", list(reversed(commits)))
        self.assertEqual(forward, backward)

    def test_repeated_commits_do_not_stack(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["fix: a", "fix: a"]).version, "1.2.4")

    def test_tuple_of_strings_accepted(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ("fix: a",)).version, "1.2.4")

    def test_mixed_commit_objects_and_strings(self) -> None:
        result = semver_bump("1.2.3", [Commit("fix: a"), "feat: b"])
        self.assertEqual(result.version, "1.3.0")

    def test_commit_body_breaking_footer_in_mixed_list(self) -> None:
        result = semver_bump("1.2.3", ["feat: a", Commit("fix: b", "BREAKING CHANGE: x")])
        self.assertEqual(result.version, "2.0.0")

    def test_footer_on_non_conventional_title_is_ignored(self) -> None:
        result = semver_bump("1.2.3", [Commit("Random", "BREAKING CHANGE: x")])
        self.assertEqual(result.version, "1.2.3")
        self.assertEqual(result.ignored, ("Random",))

    def test_parse_commit_title_full_breakdown(self) -> None:
        parsed = parse_commit_title("feat(core)!: add thing")
        self.assertEqual(
            parsed,
            ParsedCommit(type="feat", scope="core", breaking=True,
                         description="add thing", level=BumpLevel.MAJOR),
        )

    def test_parse_commit_title_without_scope(self) -> None:
        parsed = parse_commit_title("fix: a b")
        self.assertIsNotNone(parsed)
        self.assertIsNone(parsed.scope)
        self.assertEqual(parsed.description, "a b")
        self.assertIs(parsed.level, BumpLevel.PATCH)

    def test_parse_commit_title_non_conventional_returns_none(self) -> None:
        for title in ["update readme", "fix:no-space", "fix: ", "fix(): x", "1fix: x", "fix(a: x"]:
            with self.subTest(title=title):
                self.assertIsNone(parse_commit_title(title))

    def test_title_with_surrounding_whitespace_is_not_conventional(self) -> None:
        self.assertIsNone(parse_commit_title(" fix: a"))
        self.assertIsNone(parse_commit_title("fix: a "))


class TestInvalidVersion(unittest.TestCase):
    def test_non_string_version_raises_type_error(self) -> None:
        for value in [None, 123, 1.2, b"1.2.3", ["1.2.3"], ("1", "2", "3")]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    semver_bump(value, [])

    def test_empty_version_raises(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("", [])

    def test_v_prefix_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("v1.2.3", [])

    def test_missing_component_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("1.2", [])

    def test_leading_zero_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("01.2.3", [])

    def test_leading_zero_prerelease_number_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("1.2.3-rc.01", [])

    def test_whitespace_around_version_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump(" 1.2.3", [])
        with self.assertRaises(SemverBumpError):
            semver_bump("1.2.3\n", [])

    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("-1.2.3", [])

    def test_parse_version_returns_components(self) -> None:
        version = parse_version("1.2.3-rc.1+b")
        self.assertEqual((version.major, version.minor, version.patch), (1, 2, 3))
        self.assertEqual(version.prerelease, ("rc", "1"))

    def test_parse_version_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(1)


class TestInvalidPrerelease(unittest.TestCase):
    def test_non_string_prerelease_raises_type_error(self) -> None:
        for value in [1, b"rc", ["rc"], True]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    semver_bump("1.2.3", [], prerelease=value)

    def test_empty_prerelease_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("1.2.3", [], prerelease="")

    def test_dotted_prerelease_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("1.2.3", [], prerelease="rc.1")

    def test_numeric_prerelease_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("1.2.3", [], prerelease="1")

    def test_prerelease_with_space_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("1.2.3", [], prerelease="r c")

    def test_none_prerelease_means_not_given(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["fix: a"], prerelease=None).version, "1.2.4")


class TestInvalidCommits(unittest.TestCase):
    def test_non_sequence_commits_raise_type_error(self) -> None:
        for value in [None, "fix: a", b"fix: a", 3, {"fix: a"}]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    semver_bump("1.2.3", value)

    def test_non_string_non_commit_item_raises_type_error(self) -> None:
        for item in [None, 1, ["fix: a"], ("fix: a",), {"title": "fix: a"}]:
            with self.subTest(item=item):
                with self.assertRaises(TypeError):
                    semver_bump("1.2.3", [item])

    def test_empty_title_raises(self) -> None:
        for title in ["", "   ", "\t"]:
            with self.subTest(title=title):
                with self.assertRaises(SemverBumpError):
                    semver_bump("1.2.3", [title])

    def test_multiline_title_raises(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("1.2.3", ["fix: a\nfeat: b"])
        with self.assertRaises(SemverBumpError):
            semver_bump("1.2.3", ["fix: a\rb"])

    def test_commit_title_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Commit(title=None)  # type: ignore[arg-type]

    def test_commit_body_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Commit("fix: a", body=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Commit("fix: a", body=["BREAKING CHANGE: x"])  # type: ignore[arg-type]

    def test_commit_empty_title_raises(self) -> None:
        with self.assertRaises(SemverBumpError):
            Commit("")

    def test_commit_multiline_title_raises(self) -> None:
        with self.assertRaises(SemverBumpError):
            Commit("fix: a\nb")

    def test_parse_commit_title_type_checks(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)
        with self.assertRaises(SemverBumpError):
            parse_commit_title("  ")

    def test_invalid_version_reported_before_bad_commit(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("x", [""])


class TestResultType(unittest.TestCase):
    def test_result_is_frozen_dataclass(self) -> None:
        result = semver_bump("1.2.3", ["fix: a"])
        self.assertIsInstance(result, BumpResult)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.version = "9.9.9"  # type: ignore[misc]

    def test_bump_level_ordering_values(self) -> None:
        self.assertLess(BumpLevel.NONE.rank, BumpLevel.PATCH.rank)
        self.assertLess(BumpLevel.PATCH.rank, BumpLevel.MINOR.rank)
        self.assertLess(BumpLevel.MINOR.rank, BumpLevel.MAJOR.rank)

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Commit("fix: a").title = "feat: b"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
