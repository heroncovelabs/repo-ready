import dataclasses
import unittest

from repo_ready.d30b_semver_bump_154 import (
    MAX_TITLE_LENGTH,
    MAX_VERSION_LENGTH,
    BumpResult,
    CommitTitle,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
)


class TestParseVersion(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_zero_version(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))

    def test_prerelease_identifiers_are_kept(self) -> None:
        self.assertEqual(parse_version("1.0.0-rc.1").prerelease, ("rc", "1"))

    def test_alphanumeric_prerelease_with_hyphen(self) -> None:
        self.assertEqual(parse_version("2.0.0-x-1A.beta").prerelease, ("x-1A", "beta"))

    def test_build_metadata_is_validated_and_dropped(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1")))
        self.assertEqual(str(version), "1.2.3-rc.1")

    def test_str_round_trip(self) -> None:
        self.assertEqual(str(parse_version("10.20.30")), "10.20.30")

    def test_large_components_are_exact(self) -> None:
        big = "9" * 200
        self.assertEqual(parse_version(f"{big}.0.0").major, int(big))

    def test_length_boundary_accepted(self) -> None:
        text = "1.2.3-" + "a" * (MAX_VERSION_LENGTH - len("1.2.3-"))
        self.assertEqual(len(text), MAX_VERSION_LENGTH)
        self.assertEqual(parse_version(text).prerelease, ("a" * (MAX_VERSION_LENGTH - 6),))

    def test_over_length_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2.3-" + "a" * MAX_VERSION_LENGTH)

    def test_empty_string_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("")

    def test_leading_zero_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("01.2.3")

    def test_leading_zero_in_numeric_prerelease_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2.3-01")

    def test_missing_component_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2")

    def test_v_prefix_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("v1.2.3")

    def test_trailing_newline_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2.3\n")

    def test_surrounding_whitespace_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version(" 1.2.3")

    def test_empty_prerelease_identifier_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2.3-rc..1")

    def test_non_ascii_digit_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("\uff11.2.3")

    def test_non_string_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]

    def test_bytes_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(b"1.2.3")  # type: ignore[arg-type]


class TestVersionValidation(unittest.TestCase):
    def test_bool_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]

    def test_float_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 2.0, 0)  # type: ignore[arg-type]

    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1, -1, 0)

    def test_prerelease_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]

    def test_prerelease_identifier_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, (1,))  # type: ignore[arg-type]

    def test_prerelease_identifier_must_be_valid(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("rc!",))

    def test_version_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]


class TestParseCommitTitle(unittest.TestCase):
    def test_type_and_description(self) -> None:
        self.assertEqual(
            parse_commit_title("fix: handle empty input"),
            CommitTitle("fix", None, False, "handle empty input"),
        )

    def test_scope(self) -> None:
        self.assertEqual(parse_commit_title("feat(api/v2): add route").scope, "api/v2")

    def test_bang_marks_breaking(self) -> None:
        title = parse_commit_title("refactor(core)!: drop legacy flag")
        self.assertTrue(title.breaking)
        self.assertEqual(title.scope, "core")

    def test_bang_without_scope(self) -> None:
        self.assertTrue(parse_commit_title("chore!: rename").breaking)

    def test_level_of_each_kind(self) -> None:
        self.assertEqual(parse_commit_title("feat: x").level, "minor")
        self.assertEqual(parse_commit_title("fix: x").level, "patch")
        self.assertEqual(parse_commit_title("perf: x").level, "patch")
        self.assertEqual(parse_commit_title("docs: x").level, "none")
        self.assertEqual(parse_commit_title("fix!: x").level, "major")

    def test_description_length_boundary_accepted(self) -> None:
        prefix = "fix: "
        title = prefix + "d" * (MAX_TITLE_LENGTH - len(prefix))
        self.assertEqual(len(parse_commit_title(title).description), MAX_TITLE_LENGTH - len(prefix))

    def test_over_length_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("fix: " + "d" * MAX_TITLE_LENGTH)

    def test_empty_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("")

    def test_missing_colon_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("fix add thing")

    def test_missing_space_after_colon_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("fix:add thing")

    def test_uppercase_type_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("Fix: thing")

    def test_empty_description_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("fix: ")

    def test_trailing_space_in_description_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("fix: thing ")

    def test_trailing_newline_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("fix: thing\n")

    def test_embedded_newline_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("fix: thing\nmore")

    def test_empty_scope_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("fix(): thing")

    def test_non_string_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(["fix: x"])  # type: ignore[arg-type]

    def test_commit_title_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parse_commit_title("fix: x").type = "feat"  # type: ignore[misc]


class TestBumpLevel(unittest.TestCase):
    def test_empty_input_is_none(self) -> None:
        self.assertEqual(bump_level([]), "none")

    def test_feat_is_minor(self) -> None:
        self.assertEqual(bump_level(["feat: x"]), "minor")

    def test_fix_is_patch(self) -> None:
        self.assertEqual(bump_level(["fix: x"]), "patch")

    def test_perf_is_patch(self) -> None:
        self.assertEqual(bump_level(["perf: x"]), "patch")

    def test_unknown_types_are_none(self) -> None:
        self.assertEqual(bump_level(["docs: x", "chore: y", "wip: z"]), "none")

    def test_breaking_wins_over_feat(self) -> None:
        self.assertEqual(bump_level(["feat: x", "fix!: y"]), "major")

    def test_highest_level_wins(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b", "docs: c"]), "minor")

    def test_order_does_not_change_level(self) -> None:
        forward = ["fix: a", "feat: b", "docs: c"]
        self.assertEqual(bump_level(forward), bump_level(list(reversed(forward))))

    def test_accepts_generator(self) -> None:
        self.assertEqual(bump_level(t for t in ["fix: a"]), "patch")

    def test_single_string_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("fix: a")  # type: ignore[arg-type]

    def test_bytes_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(b"fix: a")  # type: ignore[arg-type]

    def test_non_iterable_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(42)  # type: ignore[arg-type]

    def test_none_item_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(["fix: a", None])  # type: ignore[list-item]

    def test_nested_list_item_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level([["fix: a"]])  # type: ignore[list-item]

    def test_malformed_title_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_level(["fix: a", "not a title"])


class TestNextVersionStable(unittest.TestCase):
    def test_patch_bump(self) -> None:
        result = next_version("1.2.3", ["fix: a"])
        self.assertEqual(result.version, Version(1, 2, 4))
        self.assertEqual(result.level, "patch")

    def test_minor_bump_resets_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a"]).version), "1.3.0")

    def test_major_bump_resets_minor_and_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat!: a"]).version), "2.0.0")

    def test_breaking_on_zero_major_goes_to_one(self) -> None:
        self.assertEqual(str(next_version("0.4.7", ["fix!: a"]).version), "1.0.0")

    def test_none_returns_current_unchanged(self) -> None:
        result = next_version("1.2.3", ["docs: a"])
        self.assertEqual(result, BumpResult("none", Version(1, 2, 3), Version(1, 2, 3)))

    def test_empty_titles_return_current_unchanged(self) -> None:
        self.assertEqual(str(next_version("1.2.3", []).version), "1.2.3")

    def test_accepts_version_object(self) -> None:
        self.assertEqual(str(next_version(Version(1, 2, 3), ["fix: a"]).version), "1.2.4")

    def test_current_value_is_returned_in_result(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]).current, Version(1, 2, 3))

    def test_large_numbers(self) -> None:
        big = 10**60
        self.assertEqual(next_version(f"{big}.0.0", ["feat: a"]).version.minor, 1)

    def test_deterministic_across_calls(self) -> None:
        titles = ["fix: a", "feat(x): b"]
        self.assertEqual(next_version("1.0.0", titles), next_version("1.0.0", titles))

    def test_invalid_current_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2", ["fix: a"])

    def test_non_string_current_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_non_str_prerelease_label_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]

    def test_bump_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            next_version("1.0.0", []).level = "major"  # type: ignore[misc]


class TestNextVersionPrerelease(unittest.TestCase):
    def test_patch_from_prerelease_releases_base(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.1", ["fix: a"]).version), "1.2.3")

    def test_minor_from_prerelease_with_zero_patch_releases_base(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", ["feat: a"]).version), "1.2.0")

    def test_minor_from_prerelease_with_nonzero_patch_bumps_minor(self) -> None:
        self.assertEqual(str(next_version("1.2.1-rc.1", ["feat: a"]).version), "1.3.0")

    def test_major_from_prerelease_of_one_zero_zero_releases_base(self) -> None:
        self.assertEqual(str(next_version("1.0.0-rc.1", ["feat!: a"]).version), "1.0.0")

    def test_major_from_prerelease_with_nonzero_minor_bumps_major(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", ["feat!: a"]).version), "2.0.0")

    def test_prerelease_with_none_level_is_unchanged(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.1", ["docs: a"]).version), "1.2.3-rc.1")

    def test_build_metadata_on_input_is_dropped(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.1+b", ["fix: a"]).version), "1.2.3")

    def test_prerelease_label_starts_at_one(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a"], prerelease="rc").version), "1.2.4-rc.1")

    def test_prerelease_label_on_minor(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a"], prerelease="beta").version), "1.3.0-beta.1")

    def test_prerelease_counter_increments_on_same_release(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc").version),
            "1.3.0-rc.2",
        )

    def test_prerelease_counter_resets_for_new_release_line(self) -> None:
        self.assertEqual(
            str(next_version("1.2.3-rc.5", ["feat: a"], prerelease="rc").version),
            "1.3.0-rc.1",
        )

    def test_prerelease_counter_resets_when_label_differs(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-beta.4", ["fix: a"], prerelease="rc").version),
            "1.3.0-rc.1",
        )

    def test_counter_is_not_incremented_for_non_numeric_suffix(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.x", ["fix: a"], prerelease="rc").version),
            "1.3.0-rc.1",
        )

    def test_counter_is_not_incremented_for_extra_identifiers(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.1.2", ["fix: a"], prerelease="rc").version),
            "1.3.0-rc.1",
        )

    def test_prerelease_none_level_keeps_current_counter(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.2", ["docs: a"], prerelease="rc").version),
            "1.3.0-rc.2",
        )

    def test_label_empty_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], prerelease="")

    def test_label_numeric_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], prerelease="1")

    def test_label_with_dot_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], prerelease="rc.1")

    def test_label_with_newline_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], prerelease="rc\n")

    def test_label_checked_even_without_releasable_titles(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", [], prerelease="bad label")


if __name__ == "__main__":
    unittest.main()
