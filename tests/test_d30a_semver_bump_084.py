"""Unit tests for repo_ready.d30a_semver_bump_084 (variant d30a-084)."""

import unittest

from repo_ready.d30a_semver_bump_084 import (
    BumpLevel,
    CommitRecord,
    ConventionalCommit,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
)

BIG = 10**30


class TestParseVersion(unittest.TestCase):
    def test_parses_core_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_parses_zero_version(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))

    def test_parses_prerelease_with_numeric_and_alpha_identifiers(self) -> None:
        version = parse_version("1.0.0-alpha.1.beta-2")
        self.assertEqual(version.prerelease, ("alpha", 1, "beta-2"))
        self.assertTrue(version.is_prerelease)

    def test_build_metadata_is_validated_and_dropped(self) -> None:
        self.assertEqual(parse_version("1.0.0+build.5"), Version(1, 0, 0))

    def test_rejects_leading_zero_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("01.2.3")

    def test_rejects_leading_zero_numeric_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0.0-rc.01")

    def test_rejects_v_prefix(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("v1.2.3")

    def test_rejects_whitespace(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version(" 1.2.3")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("")

    def test_rejects_empty_prerelease_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0.0-alpha..1")

    def test_rejects_invalid_build_metadata(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0.0+")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(["1.2.3"])  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]

    def test_accepts_large_components(self) -> None:
        self.assertEqual(parse_version(f"{BIG}.0.0").major, BIG)

    def test_rejects_component_beyond_digit_limit(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1" * 5000 + ".0.0")


class TestVersion(unittest.TestCase):
    def test_str_round_trip(self) -> None:
        self.assertEqual(str(Version(1, 2, 3, ("rc", 4))), "1.2.3-rc.4")
        self.assertEqual(str(parse_version("2.0.0")), "2.0.0")

    def test_rejects_bool_component(self) -> None:
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]

    def test_rejects_negative_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)

    def test_rejects_float_component(self) -> None:
        with self.assertRaises(TypeError):
            Version(1.0, 0, 0)  # type: ignore[arg-type]

    def test_rejects_list_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]

    def test_rejects_invalid_prerelease_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("rc.1",))

    def test_rejects_bool_prerelease_identifier(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, (True,))  # type: ignore[arg-type]

    def test_final_release_is_greater_than_its_prerelease(self) -> None:
        self.assertLess(parse_version("1.0.0-rc.1"), parse_version("1.0.0"))

    def test_prerelease_identifier_precedence(self) -> None:
        ordered = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
        ]
        versions = [parse_version(v) for v in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_numeric_identifiers_compare_as_integers(self) -> None:
        self.assertLess(parse_version("1.0.0-rc.9"), parse_version("1.0.0-rc.10"))

    def test_numeric_identifier_lower_than_alphanumeric(self) -> None:
        self.assertLess(parse_version("1.0.0-1"), parse_version("1.0.0-a"))

    def test_comparison_with_non_version_returns_not_implemented(self) -> None:
        self.assertIs(Version(1, 0, 0).__lt__("1.0.0"), NotImplemented)

    def test_ordering_operators(self) -> None:
        low, high = Version(1, 0, 0), Version(1, 0, 1)
        self.assertTrue(low <= low and low >= low and high > low and high >= low)
        self.assertFalse(low > high)


class TestCommitRecord(unittest.TestCase):
    def test_defaults_body_to_empty(self) -> None:
        self.assertEqual(CommitRecord("fix: x").body, "")

    def test_rejects_non_string_title(self) -> None:
        with self.assertRaises(TypeError):
            CommitRecord(["fix: x"])  # type: ignore[arg-type]

    def test_rejects_non_string_body(self) -> None:
        with self.assertRaises(TypeError):
            CommitRecord("fix: x", body=None)  # type: ignore[arg-type]


class TestParseCommit(unittest.TestCase):
    def test_feat_implies_minor(self) -> None:
        commit = parse_commit("feat: add export")
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "add export")
        self.assertEqual(commit.bump, BumpLevel.MINOR)
        self.assertFalse(commit.breaking)

    def test_fix_and_perf_imply_patch(self) -> None:
        self.assertEqual(parse_commit("fix: a").bump, BumpLevel.PATCH)
        self.assertEqual(parse_commit("perf(core): b").bump, BumpLevel.PATCH)

    def test_other_types_do_not_release(self) -> None:
        for title in ("docs: a", "chore: b", "ci(x): c", "style: d"):
            with self.subTest(title=title):
                self.assertIsNone(parse_commit(title).bump)

    def test_scope_is_captured(self) -> None:
        self.assertEqual(parse_commit("fix(parser): trim").scope, "parser")

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("FEAT: x").type, "feat")

    def test_bang_marks_breaking_with_major_bump(self) -> None:
        commit = parse_commit("docs(api)!: drop legacy")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.bump, BumpLevel.MAJOR)

    def test_breaking_change_footer_in_body(self) -> None:
        record = CommitRecord("fix: rename", "details\n\nBREAKING CHANGE: names changed")
        self.assertTrue(parse_commit(record).breaking)

    def test_breaking_change_footer_with_hyphen(self) -> None:
        record = CommitRecord("chore: x", "BREAKING-CHANGE: removed flag")
        commit = parse_commit(record)
        self.assertEqual(commit.bump, BumpLevel.MAJOR)

    def test_breaking_footer_must_start_a_line(self) -> None:
        record = CommitRecord("fix: x", "not a BREAKING CHANGE: inline")
        self.assertFalse(parse_commit(record).breaking)

    def test_returns_conventional_commit(self) -> None:
        self.assertIsInstance(parse_commit("fix: x"), ConventionalCommit)

    def test_rejects_plain_message(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit("Merge branch 'main'")

    def test_rejects_empty_description(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit("fix: ")

    def test_rejects_empty_scope(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit("fix(): x")

    def test_rejects_missing_space_after_colon(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit("fix:x")

    def test_rejects_multiline_title(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit("fix: a\nfeat: b")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit("")

    def test_rejects_bytes(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(b"fix: x")  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_rejects_dict_record(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit({"title": "fix: x"})  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_empty_sequence_has_no_bump(self) -> None:
        self.assertIsNone(bump_level([]))

    def test_non_releasing_commits_have_no_bump(self) -> None:
        self.assertIsNone(bump_level(["docs: a", "chore: b"]))

    def test_highest_level_wins(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b", "docs: c"]), BumpLevel.MINOR)

    def test_breaking_dominates(self) -> None:
        self.assertEqual(bump_level(["feat: a", "fix!: b"]), BumpLevel.MAJOR)

    def test_result_is_order_independent(self) -> None:
        a = ["fix: a", "feat: b", "chore: c"]
        self.assertEqual(bump_level(a), bump_level(list(reversed(a))))

    def test_malformed_record_fails_even_if_it_cannot_change_result(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_level(["feat: a", "not conventional"])

    def test_accepts_commit_records(self) -> None:
        self.assertEqual(bump_level([CommitRecord("fix: a")]), BumpLevel.PATCH)

    def test_rejects_single_string_instead_of_list(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("feat: a")  # type: ignore[arg-type]

    def test_rejects_single_record_instead_of_list(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(CommitRecord("feat: a"))  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(42)  # type: ignore[arg-type]

    def test_rejects_list_element_that_is_a_list(self) -> None:
        with self.assertRaises(TypeError):
            bump_level([["feat: a"]])  # type: ignore[list-item]


class TestNextVersion(unittest.TestCase):
    def test_patch_bump(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a"])), "1.2.4")

    def test_minor_bump_resets_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a", "fix: b"])), "1.3.0")

    def test_major_bump_resets_minor_and_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat!: a"])), "2.0.0")

    def test_breaking_footer_on_zero_major_bumps_major(self) -> None:
        self.assertEqual(
            str(next_version("0.4.2", [CommitRecord("fix: a", "BREAKING CHANGE: b")])),
            "1.0.0",
        )

    def test_no_releasing_commits_returns_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["docs: a"]))

    def test_empty_commits_returns_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", []))

    def test_accepts_version_object(self) -> None:
        self.assertEqual(str(next_version(Version(0, 1, 0), ["feat: a"])), "0.2.0")

    def test_drops_existing_prerelease_when_bumping_final(self) -> None:
        self.assertEqual(str(next_version("1.3.0-rc.2", ["feat: a"])), "1.3.0")

    def test_patch_on_prerelease_absorbed_by_its_core(self) -> None:
        self.assertEqual(str(next_version("1.3.0-rc.2", ["fix: a"])), "1.3.0")

    def test_patch_on_prerelease_with_patch_is_absorbed_too(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.1", ["fix: a"])), "1.2.3")

    def test_minor_on_prerelease_with_patch_moves_core(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.1", ["feat: a"])), "1.3.0")

    def test_major_on_prerelease_of_x_zero_zero_is_absorbed(self) -> None:
        self.assertEqual(str(next_version("2.0.0-rc.1", ["feat!: a"])), "2.0.0")

    def test_major_on_prerelease_with_minor_moves_core(self) -> None:
        self.assertEqual(str(next_version("2.1.0-rc.1", ["feat!: a"])), "3.0.0")

    def test_prerelease_starts_at_one(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a"], prerelease="rc")), "1.3.0-rc.1")

    def test_prerelease_increments_matching_label(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.1", ["feat: a"], prerelease="rc")), "1.3.0-rc.2"
        )

    def test_prerelease_increment_keeps_other_identifiers(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.1.4", ["fix: a"], prerelease="rc")), "1.3.0-rc.1.5"
        )

    def test_prerelease_with_different_label_restarts(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-beta.4", ["feat: a"], prerelease="rc")), "1.3.0-rc.1"
        )

    def test_prerelease_of_other_core_restarts(self) -> None:
        self.assertEqual(
            str(next_version("1.2.1-rc.5", ["feat: a"], prerelease="rc")), "1.3.0-rc.1"
        )

    def test_prerelease_without_release_commits_returns_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["ci: a"], prerelease="rc"))

    def test_large_versions_do_not_overflow(self) -> None:
        self.assertEqual(str(next_version(f"{BIG}.0.0", ["feat!: a"])), f"{BIG + 1}.0.0")

    def test_rejects_malformed_current_version(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("v1.2.3", ["fix: a"])

    def test_rejects_non_string_current_version(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_rejects_malformed_commit(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2.3", ["fix: a", "bogus"])

    def test_rejects_empty_string_prerelease_label(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2.3", ["fix: a"], prerelease="")

    def test_rejects_numeric_prerelease_label(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2.3", ["fix: a"], prerelease="1")

    def test_rejects_non_string_prerelease_label(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", ["fix: a"], prerelease=1)  # type: ignore[arg-type]

    def test_rejects_bool_prerelease_label(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", ["fix: a"], prerelease=False)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
