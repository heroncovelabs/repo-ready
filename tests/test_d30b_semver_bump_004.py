import dataclasses
import unittest

from repo_ready.d30b_semver_bump_004 import (
    BumpLevel,
    ConventionalCommit,
    SemVer,
    SemverBumpError,
    bump_level_for,
    next_version,
    parse_commit_title,
    parse_commit_titles,
    parse_version,
)


class TestParseVersion(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), SemVer(1, 2, 3))

    def test_zero_version_is_valid(self) -> None:
        self.assertEqual(parse_version("0.0.0"), SemVer(0, 0, 0))

    def test_prerelease_and_build_are_parsed(self) -> None:
        version = parse_version("1.0.0-alpha.1+exp.sha.5114f85")
        self.assertEqual(version.prerelease, ("alpha", "1"))
        self.assertEqual(version.build, ("exp", "sha", "5114f85"))

    def test_str_round_trips(self) -> None:
        text = "2.1.0-rc.1+build.7"
        self.assertEqual(str(parse_version(text)), text)

    def test_large_numbers_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.0").major, big)

    def test_leading_zero_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("01.2.3")

    def test_leading_zero_numeric_prerelease_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0.0-01")

    def test_v_prefix_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("v1.2.3")

    def test_trailing_newline_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2.3\n")

    def test_unicode_digit_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("\u0661.2.3")

    def test_missing_component_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2")

    def test_empty_string_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("")

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 123, b"1.2.3", ["1.2.3"], SemVer(1, 2, 3)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_version(bad)


class TestSemVerValidation(unittest.TestCase):
    def test_bool_component_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)

    def test_float_component_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 2.0, 3)

    def test_negative_component_raises_value_error(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1, -1, 0)

    def test_prerelease_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=["rc", "1"])  # type: ignore[arg-type]

    def test_prerelease_identifier_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=(1,))  # type: ignore[arg-type]

    def test_invalid_prerelease_identifier_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1, 0, 0, prerelease=("rc.1",))

    def test_build_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, build="x")  # type: ignore[arg-type]

    def test_invalid_build_identifier_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1, 0, 0, build=("",))

    def test_core_version_drops_suffixes(self) -> None:
        self.assertEqual(parse_version("1.2.3-rc.1+b").core_version(), SemVer(1, 2, 3))

    def test_core_property(self) -> None:
        self.assertEqual(SemVer(4, 5, 6).core, (4, 5, 6))


class TestOrdering(unittest.TestCase):
    def test_precedence_follows_spec_example(self) -> None:
        ordered = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
            "2.0.0",
            "2.1.0",
            "2.1.1",
        ]
        versions = [parse_version(text) for text in reversed(ordered)]
        self.assertEqual([str(v) for v in sorted(versions)], ordered)

    def test_numeric_identifiers_compare_numerically(self) -> None:
        self.assertLess(parse_version("1.0.0-2"), parse_version("1.0.0-10"))

    def test_numeric_identifier_ranks_below_alphanumeric(self) -> None:
        self.assertLess(parse_version("1.0.0-9"), parse_version("1.0.0-a"))

    def test_build_metadata_ignored_for_equality(self) -> None:
        self.assertEqual(parse_version("1.0.0+a"), parse_version("1.0.0+b"))

    def test_release_is_greater_than_its_prerelease(self) -> None:
        self.assertGreater(parse_version("1.0.0"), parse_version("1.0.0-rc.9"))

    def test_comparison_with_non_version_is_not_implemented(self) -> None:
        self.assertIs(SemVer(1, 0, 0).__lt__("1.0.0"), NotImplemented)

    def test_sorting_is_deterministic_for_shuffled_input(self) -> None:
        texts = ["2.0.0", "1.0.0-rc.1", "1.0.0", "0.9.0", "1.0.0-alpha"]
        forward = sorted(parse_version(t) for t in texts)
        backward = sorted(parse_version(t) for t in reversed(texts))
        self.assertEqual(forward, backward)


class TestParseCommitTitle(unittest.TestCase):
    def test_simple_feat(self) -> None:
        commit = parse_commit_title("feat: add export")
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "add export")
        self.assertFalse(commit.breaking)

    def test_scope_is_captured(self) -> None:
        self.assertEqual(parse_commit_title("fix(api): handle nulls").scope, "api")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit_title("refactor(core)!: rename entry point")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.type, "refactor")

    def test_type_is_case_folded(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: loud").type, "feat")

    def test_missing_colon_space_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat:add export")

    def test_empty_description_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat: ")

    def test_blank_scope_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("fix( ): thing")

    def test_surrounding_whitespace_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title(" feat: add")

    def test_newline_in_title_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat: add\nfix: other")

    def test_trailing_newline_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat: add\n")

    def test_empty_title_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("")

    def test_non_string_title_raises_type_error(self) -> None:
        for bad in (None, ["feat: x"], b"feat: x", 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit_title(bad)

    def test_commit_rejects_non_bool_breaking(self) -> None:
        with self.assertRaises(TypeError):
            ConventionalCommit(
                title="feat: x", type="feat", scope=None, description="x", breaking=1  # type: ignore[arg-type]
            )

    def test_commit_levels(self) -> None:
        self.assertEqual(parse_commit_title("feat: x").level, BumpLevel.MINOR)
        self.assertEqual(parse_commit_title("fix: x").level, BumpLevel.PATCH)
        self.assertEqual(parse_commit_title("perf: x").level, BumpLevel.PATCH)
        self.assertEqual(parse_commit_title("docs: x").level, BumpLevel.NONE)
        self.assertEqual(parse_commit_title("docs!: x").level, BumpLevel.MAJOR)


class TestParseCommitTitles(unittest.TestCase):
    def test_empty_list_gives_empty_tuple(self) -> None:
        self.assertEqual(parse_commit_titles([]), ())

    def test_order_is_preserved(self) -> None:
        commits = parse_commit_titles(("fix: a", "feat: b"))
        self.assertEqual([c.type for c in commits], ["fix", "feat"])

    def test_malformed_item_reports_its_index(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            parse_commit_titles(["fix: ok", "not a title"])
        self.assertIn("titles[1]", str(ctx.exception))

    def test_string_input_is_rejected_not_iterated(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_titles("feat: a")

    def test_none_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_titles(None)

    def test_non_string_item_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_titles(["fix: ok", ["feat: nested"]])

    def test_list_item_inside_set_style_input_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_titles({"feat: a"})


class TestBumpLevelFor(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertEqual(bump_level_for([]), BumpLevel.NONE)

    def test_only_non_releasing_types_is_none(self) -> None:
        self.assertEqual(bump_level_for(["docs: a", "chore: b"]), BumpLevel.NONE)

    def test_highest_level_wins_regardless_of_order(self) -> None:
        a = ["fix: a", "feat: b", "docs!: c"]
        self.assertEqual(bump_level_for(a), BumpLevel.MAJOR)
        self.assertEqual(bump_level_for(list(reversed(a))), BumpLevel.MAJOR)

    def test_feat_beats_fix(self) -> None:
        self.assertEqual(bump_level_for(["fix: a", "feat: b"]), BumpLevel.MINOR)

    def test_level_ordering(self) -> None:
        self.assertLess(BumpLevel.NONE, BumpLevel.PATCH)
        self.assertLess(BumpLevel.PATCH, BumpLevel.MINOR)
        self.assertLess(BumpLevel.MINOR, BumpLevel.MAJOR)


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a"])), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a", "fix: b"])), "1.3.0")

    def test_breaking_bumps_major_and_resets_lower(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat!: a"])), "2.0.0")

    def test_bang_after_scope_is_breaking(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix(api)!: a"])), "2.0.0")

    def test_zero_major_breaking_goes_to_one(self) -> None:
        self.assertEqual(str(next_version("0.4.2", ["feat!: a"])), "1.0.0")

    def test_no_releasable_titles_returns_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["docs: a", "ci: b"]))

    def test_empty_titles_return_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", []))

    def test_accepts_semver_instance(self) -> None:
        self.assertEqual(str(next_version(SemVer(0, 1, 0), ["fix: a"])), "0.1.1")

    def test_build_metadata_is_not_carried_over(self) -> None:
        self.assertEqual(str(next_version("1.0.0+meta", ["fix: a"])), "1.0.1")

    def test_large_version_boundary(self) -> None:
        big = 10**20
        self.assertEqual(str(next_version(f"{big}.0.0", ["feat!: a"])), f"{big + 1}.0.0")

    def test_result_is_independent_of_title_order(self) -> None:
        titles = ["fix: a", "feat: b", "chore: c"]
        self.assertEqual(
            next_version("1.0.0", titles), next_version("1.0.0", list(reversed(titles)))
        )

    def test_malformed_current_version_raises(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2", ["fix: a"])

    def test_wrong_current_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_malformed_title_raises(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "oops"])

    def test_wrong_titles_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]

    def test_non_string_prerelease_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["feat: a"], prerelease=1)  # type: ignore[arg-type]

    def test_invalid_prerelease_label_raises(self) -> None:
        for bad in ("", "1rc", "rc.1", "rc\n", "-rc"):
            with self.subTest(bad=bad), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["feat: a"], prerelease=bad)


class TestPrerelease(unittest.TestCase):
    def test_new_prerelease_from_stable(self) -> None:
        self.assertEqual(
            str(next_version("1.2.3", ["feat: a"], prerelease="rc")), "1.3.0-rc.1"
        )

    def test_prerelease_counter_increments_same_core(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc")), "1.3.0-rc.2"
        )

    def test_prerelease_counter_handles_multi_digit(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.9", ["fix: a"], prerelease="rc")), "1.3.0-rc.10"
        )

    def test_different_label_starts_new_train(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.2", ["feat: a"], prerelease="beta")),
            "1.3.0-beta.1",
        )

    def test_breaking_change_during_prerelease_starts_new_major_train(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.2", ["feat!: a"], prerelease="rc")), "2.0.0-rc.1"
        )

    def test_prerelease_with_no_releasable_titles_returns_none(self) -> None:
        self.assertIsNone(next_version("1.3.0-rc.2", ["docs: a"], prerelease="rc"))

    def test_fix_finalises_pending_prerelease(self) -> None:
        self.assertEqual(str(next_version("1.3.0-rc.2", ["fix: a"])), "1.3.0")

    def test_feat_finalises_patch_zero_prerelease(self) -> None:
        self.assertEqual(str(next_version("1.3.0-rc.2", ["feat: a"])), "1.3.0")

    def test_feat_on_prerelease_with_patch_bumps_minor(self) -> None:
        self.assertEqual(str(next_version("1.3.1-rc.1", ["feat: a"])), "1.4.0")

    def test_breaking_finalises_zero_prerelease(self) -> None:
        self.assertEqual(str(next_version("2.0.0-rc.1", ["feat!: a"])), "2.0.0")

    def test_breaking_on_minor_prerelease_bumps_major(self) -> None:
        self.assertEqual(str(next_version("2.1.0-rc.1", ["feat!: a"])), "3.0.0")

    def test_non_numeric_counter_restarts_at_one_on_same_core(self) -> None:
        self.assertEqual(
            str(next_version("1.0.0-rc.x", ["fix: a"], prerelease="rc")), "1.0.0-rc.1"
        )

    def test_release_is_after_its_prerelease(self) -> None:
        pending = next_version("1.3.0-rc.1", ["fix: a"])
        self.assertIsNotNone(pending)
        self.assertGreater(pending, parse_version("1.3.0-rc.9"))


class TestDataclassShape(unittest.TestCase):
    def test_semver_is_frozen(self) -> None:
        version = SemVer(1, 0, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            version.major = 2  # type: ignore[misc]

    def test_conventional_commit_is_frozen(self) -> None:
        commit = parse_commit_title("fix: a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            commit.type = "feat"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
