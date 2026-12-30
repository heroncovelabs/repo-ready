import dataclasses
import unittest

from repo_ready.d30b_semver_bump_074 import (
    BumpLevel,
    CommitTitle,
    InvalidCommitTitleError,
    InvalidVersionError,
    SemVer,
    SemverBumpError,
    bump_level,
    next_version,
    parse_commit_title,
)


class TestSemVerParse(unittest.TestCase):
    def test_core_version(self) -> None:
        self.assertEqual(SemVer.parse("1.2.3"), SemVer(1, 2, 3, ()))

    def test_zero_version(self) -> None:
        self.assertEqual(str(SemVer.parse("0.0.0")), "0.0.0")

    def test_prerelease_identifiers(self) -> None:
        self.assertEqual(SemVer.parse("1.0.0-alpha.1").prerelease, ("alpha", "1"))

    def test_prerelease_with_hyphen_and_leading_digit_text(self) -> None:
        self.assertEqual(SemVer.parse("1.0.0-0A.is.legacy").prerelease, ("0A", "is", "legacy"))

    def test_str_round_trip(self) -> None:
        for text in ("0.1.0", "10.20.30", "1.0.0-rc.1", "2.0.0-x-y.0"):
            self.assertEqual(str(SemVer.parse(text)), text)

    def test_large_numbers_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(SemVer.parse(f"{big}.0.0").major, big)

    def test_rejects_leading_zero(self) -> None:
        for text in ("01.0.0", "1.02.0", "1.0.03"):
            with self.assertRaises(InvalidVersionError, msg=text):
                SemVer.parse(text)

    def test_rejects_leading_v(self) -> None:
        with self.assertRaises(InvalidVersionError):
            SemVer.parse("v1.0.0")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(InvalidVersionError):
            SemVer.parse("1.0")

    def test_rejects_build_metadata(self) -> None:
        with self.assertRaises(InvalidVersionError):
            SemVer.parse("1.0.0+build.5")

    def test_rejects_leading_zero_numeric_prerelease(self) -> None:
        with self.assertRaises(InvalidVersionError):
            SemVer.parse("1.0.0-rc.01")

    def test_rejects_empty_prerelease_identifier(self) -> None:
        with self.assertRaises(InvalidVersionError):
            SemVer.parse("1.0.0-rc.")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(InvalidVersionError):
            SemVer.parse("1.0.0\n")

    def test_rejects_unicode_digits(self) -> None:
        with self.assertRaises(InvalidVersionError):
            SemVer.parse("\u0661.0.0")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(InvalidVersionError):
            SemVer.parse("")

    def test_rejects_non_str_with_type_error(self) -> None:
        for value in (None, 1, b"1.0.0", ["1.0.0"]):
            with self.assertRaises(TypeError):
                SemVer.parse(value)  # type: ignore[arg-type]


class TestSemVerDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            SemVer(1, 0, 0).major = 2  # type: ignore[misc]

    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            SemVer(-1, 0, 0)

    def test_bool_component_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)  # type: ignore[arg-type]

    def test_float_component_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1.0, 0, 0)  # type: ignore[arg-type]

    def test_prerelease_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, ["rc", "1"])  # type: ignore[arg-type]

    def test_prerelease_identifier_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, ("rc", 1))  # type: ignore[arg-type]

    def test_prerelease_identifier_must_be_valid(self) -> None:
        with self.assertRaises(InvalidVersionError):
            SemVer(1, 0, 0, ("rc.1",))

    def test_prerelease_identifier_rejects_leading_zero(self) -> None:
        with self.assertRaises(InvalidVersionError):
            SemVer(1, 0, 0, ("01",))


class TestParseCommitTitle(unittest.TestCase):
    def test_plain_feat(self) -> None:
        self.assertEqual(
            parse_commit_title("feat: add export"),
            CommitTitle("feat", None, "add export", False),
        )

    def test_scope(self) -> None:
        self.assertEqual(parse_commit_title("fix(api/v2): trim").scope, "api/v2")

    def test_breaking_marker(self) -> None:
        commit = parse_commit_title("refactor(core)!: drop shim")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.level, BumpLevel.MAJOR)

    def test_type_is_normalised_to_lower_case(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: x").type, "feat")

    def test_level_by_type(self) -> None:
        cases = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH,
                 "docs": BumpLevel.NONE, "chore": BumpLevel.NONE, "ci": BumpLevel.NONE}
        for commit_type, level in cases.items():
            self.assertEqual(parse_commit_title(f"{commit_type}: x").level, level, commit_type)

    def test_unknown_type_is_none_level(self) -> None:
        self.assertEqual(parse_commit_title("wip: x").level, BumpLevel.NONE)

    def test_description_keeps_inner_spaces_and_colons(self) -> None:
        self.assertEqual(parse_commit_title("fix: a: b  c").description, "a: b  c")

    def test_rejects_missing_colon_space(self) -> None:
        for title in ("feat:x", "feat : x", "feat:  x"):
            with self.assertRaises(InvalidCommitTitleError, msg=title):
                parse_commit_title(title)

    def test_rejects_empty_scope(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("fix(): x")

    def test_rejects_blank_description(self) -> None:
        for title in ("fix:  ", "fix: ", "fix:  x "):
            with self.assertRaises(InvalidCommitTitleError, msg=title):
                parse_commit_title(title)

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("fix: x\n")

    def test_rejects_embedded_newline(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("fix: x\ny")

    def test_rejects_plain_sentence(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("Update readme")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("")

    def test_rejects_non_str_with_type_error(self) -> None:
        for value in (None, 3, b"fix: x", ("fix: x",)):
            with self.assertRaises(TypeError):
                parse_commit_title(value)  # type: ignore[arg-type]

    def test_errors_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit_title("nope")
        self.assertTrue(issubclass(InvalidCommitTitleError, SemverBumpError))


class TestBumpLevel(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIs(bump_level([]), BumpLevel.NONE)

    def test_highest_level_wins_in_any_order(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        self.assertIs(bump_level(titles), BumpLevel.MINOR)
        self.assertIs(bump_level(list(reversed(titles))), BumpLevel.MINOR)

    def test_breaking_beats_everything(self) -> None:
        self.assertIs(bump_level(["feat: a", "fix!: b", "fix: c"]), BumpLevel.MAJOR)

    def test_generator_input(self) -> None:
        self.assertIs(bump_level(t for t in ["fix: a"]), BumpLevel.PATCH)

    def test_tuple_input(self) -> None:
        self.assertIs(bump_level(("perf: a",)), BumpLevel.PATCH)

    def test_single_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("feat: a")  # type: ignore[arg-type]

    def test_bytes_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(b"feat: a")  # type: ignore[arg-type]

    def test_non_iterable_is_type_error(self) -> None:
        for value in (None, 5):
            with self.assertRaises(TypeError):
                bump_level(value)  # type: ignore[arg-type]

    def test_nested_list_element_is_type_error_not_hash_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(["feat: a", ["fix: b"]])  # type: ignore[list-item]

    def test_non_str_element_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(["feat: a", None])  # type: ignore[list-item]

    def test_malformed_element_is_value_error(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            bump_level(["feat: a", "garbage"])


class TestNextVersionRelease(unittest.TestCase):
    def test_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a"])), "1.2.4")

    def test_minor_resets_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a", "feat: b"])), "1.3.0")

    def test_major_resets_minor_and_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat!: a", "fix: b"])), "2.0.0")

    def test_zero_major_breaking_goes_to_one(self) -> None:
        self.assertEqual(str(next_version("0.4.9", ["fix!: a"])), "1.0.0")

    def test_no_releasable_commits_returns_none(self) -> None:
        self.assertIsNone(next_version("1.0.0", ["docs: a", "chore: b"]))

    def test_no_titles_returns_none(self) -> None:
        self.assertIsNone(next_version("1.0.0", []))

    def test_accepts_semver_instance(self) -> None:
        self.assertEqual(str(next_version(SemVer(0, 0, 1), ["feat: a"])), "0.1.0")

    def test_boundary_large_patch(self) -> None:
        self.assertEqual(str(next_version(f"0.0.{10**20}", ["fix: a"])), f"0.0.{10**20 + 1}")

    def test_release_drops_existing_prerelease(self) -> None:
        self.assertEqual(str(next_version("1.3.0-rc.2", ["fix: a"])), "1.3.0")

    def test_pending_prerelease_breaking_on_zero_minor_is_release(self) -> None:
        self.assertEqual(str(next_version("1.0.0-rc.1", ["feat!: a"])), "1.0.0")

    def test_pending_prerelease_breaking_after_minor_bumps_major(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", ["feat!: a"])), "2.0.0")

    def test_pending_prerelease_feat_on_patch_bumps_minor(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.1", ["feat: a"])), "1.3.0")

    def test_pending_prerelease_fix_keeps_core(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.1", ["fix: a"])), "1.2.3")

    def test_pending_prerelease_feat_on_minor_core_keeps_core(self) -> None:
        self.assertEqual(str(next_version("1.2.0-beta.3", ["feat: a"])), "1.2.0")

    def test_bad_current_version_is_invalid_version(self) -> None:
        with self.assertRaises(InvalidVersionError):
            next_version("1.0", ["fix: a"])

    def test_bad_current_type_is_type_error(self) -> None:
        for value in (None, 1, ["1.0.0"]):
            with self.assertRaises(TypeError):
                next_version(value, ["fix: a"])  # type: ignore[arg-type]

    def test_malformed_title_raises(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            next_version("1.0.0", ["fix: a", "bad title"])

    def test_string_titles_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]

    def test_result_is_independent_of_title_order(self) -> None:
        a = next_version("2.1.0", ["fix: a", "feat!: b", "perf: c"])
        b = next_version("2.1.0", ["perf: c", "feat!: b", "fix: a"])
        self.assertEqual(a, b)


class TestNextVersionPrerelease(unittest.TestCase):
    def test_first_prerelease_of_minor(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a"], prerelease="rc")), "1.3.0-rc.1")

    def test_first_prerelease_of_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a"], prerelease="beta")), "1.2.4-beta.1")

    def test_first_prerelease_of_major(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix!: a"], prerelease="rc")), "2.0.0-rc.1")

    def test_counter_increments_for_same_target_and_label(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.1", ["feat: a"], prerelease="rc")), "1.3.0-rc.2"
        )

    def test_counter_resets_for_different_label(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-beta.4", ["feat: a"], prerelease="rc")), "1.3.0-rc.1"
        )

    def test_counter_resets_for_new_target(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.4", ["feat!: a"], prerelease="rc")), "2.0.0-rc.1"
        )

    def test_counter_handles_multi_digit(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.9", ["fix: a"], prerelease="rc")), "1.3.0-rc.10"
        )

    def test_non_numeric_counter_restarts(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.x", ["fix: a"], prerelease="rc")), "1.3.0-rc.1"
        )

    def test_no_releasable_commits_with_prerelease_is_none(self) -> None:
        self.assertIsNone(next_version("1.0.0", ["docs: a"], prerelease="rc"))

    def test_empty_label_is_invalid(self) -> None:
        with self.assertRaises(InvalidVersionError):
            next_version("1.0.0", ["fix: a"], prerelease="")

    def test_numeric_label_is_invalid(self) -> None:
        with self.assertRaises(InvalidVersionError):
            next_version("1.0.0", ["fix: a"], prerelease="1")

    def test_dotted_label_is_invalid(self) -> None:
        with self.assertRaises(InvalidVersionError):
            next_version("1.0.0", ["fix: a"], prerelease="rc.1")

    def test_label_with_newline_is_invalid(self) -> None:
        with self.assertRaises(InvalidVersionError):
            next_version("1.0.0", ["fix: a"], prerelease="rc\n")

    def test_label_wrong_type_is_type_error(self) -> None:
        for value in (5, ["rc"], b"rc"):
            with self.assertRaises(TypeError):
                next_version("1.0.0", ["fix: a"], prerelease=value)  # type: ignore[arg-type]

    def test_prerelease_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], "rc")  # type: ignore[misc]


class TestErrorHierarchy(unittest.TestCase):
    def test_subclasses(self) -> None:
        self.assertTrue(issubclass(InvalidVersionError, SemverBumpError))
        self.assertTrue(issubclass(InvalidCommitTitleError, SemverBumpError))
        self.assertTrue(issubclass(SemverBumpError, ValueError))


if __name__ == "__main__":
    unittest.main()
