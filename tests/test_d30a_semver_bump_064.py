import dataclasses
import unittest

from repo_ready.d30a_semver_bump_064 import (
    MAX_NUMERIC,
    BumpLevel,
    BumpResult,
    ConventionalCommit,
    Version,
    compute_bump,
    parse_commit,
    parse_version,
    sort_versions,
)


class TestParseVersion(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_zero_version(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))

    def test_prerelease_and_build(self) -> None:
        version = parse_version("1.0.0-alpha.1+build.5")
        self.assertEqual(version.prerelease, ("alpha", "1"))
        self.assertEqual(version.build, ("build", "5"))
        self.assertEqual(str(version), "1.0.0-alpha.1+build.5")

    def test_numeric_prerelease_zero_allowed(self) -> None:
        self.assertEqual(parse_version("1.0.0-0").prerelease, ("0",))

    def test_build_may_have_leading_zeros(self) -> None:
        self.assertEqual(parse_version("1.0.0+001").build, ("001",))

    def test_boundary_max_numeric(self) -> None:
        self.assertEqual(parse_version(f"{MAX_NUMERIC}.0.0").major, MAX_NUMERIC)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_version(["1.0.0"])  # type: ignore[arg-type]

    def test_rejects_leading_v(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("v1.0.0")

    def test_rejects_leading_zero_component(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("01.0.0")

    def test_rejects_leading_zero_numeric_prerelease(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.0.0-01")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.0")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.0.0\n")

    def test_rejects_empty_prerelease_identifier(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.0.0-alpha..1")

    def test_rejects_oversized_component(self) -> None:
        with self.assertRaises(ValueError):
            parse_version(f"{MAX_NUMERIC + 1}.0.0")

    def test_rejects_huge_component_without_conversion_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("9" * 5000 + ".0.0")


class TestVersionValidation(unittest.TestCase):
    def test_rejects_bool_component(self) -> None:
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]

    def test_rejects_float_component(self) -> None:
        with self.assertRaises(TypeError):
            Version(1.0, 0, 0)  # type: ignore[arg-type]

    def test_rejects_negative_component(self) -> None:
        with self.assertRaises(ValueError):
            Version(-1, 0, 0)

    def test_rejects_oversized_component(self) -> None:
        with self.assertRaises(ValueError):
            Version(MAX_NUMERIC + 1, 0, 0)

    def test_rejects_list_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]

    def test_rejects_non_string_prerelease_item(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, prerelease=(["rc"],))  # type: ignore[arg-type]

    def test_rejects_invalid_prerelease_identifier(self) -> None:
        with self.assertRaises(ValueError):
            Version(1, 0, 0, prerelease=("rc.1",))

    def test_rejects_invalid_build_identifier(self) -> None:
        with self.assertRaises(ValueError):
            Version(1, 0, 0, build=("",))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parse_version("1.0.0").major = 2  # type: ignore[misc]


class TestParseCommit(unittest.TestCase):
    def test_feat_with_scope(self) -> None:
        commit = parse_commit("feat(api): add export")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.description, "add export")
        self.assertFalse(commit.breaking)

    def test_no_scope(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.level, BumpLevel.PATCH)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.level, BumpLevel.MAJOR)

    def test_breaking_footer_in_body(self) -> None:
        body = "Details here.\n\nBREAKING CHANGE: config keys renamed"
        self.assertTrue(parse_commit("refactor: rename keys", body).breaking)

    def test_breaking_hyphen_footer_in_body(self) -> None:
        body = "BREAKING-CHANGE: removed flag"
        self.assertTrue(parse_commit("chore: cleanup", body).breaking)

    def test_breaking_footer_must_start_line(self) -> None:
        body = "not a footer BREAKING CHANGE: nope"
        self.assertFalse(parse_commit("chore: cleanup", body).breaking)

    def test_header_round_trip(self) -> None:
        self.assertEqual(parse_commit("feat(ui)!: new layout").header, "feat(ui)!: new layout")

    def test_rejects_non_string_title(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_rejects_non_string_body(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit("fix: x", None)  # type: ignore[arg-type]

    def test_rejects_non_conventional_title(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("Update readme")

    def test_rejects_uppercase_type(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("Feat: add thing")

    def test_rejects_missing_space(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("fix:no space")

    def test_rejects_empty_description(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("fix: ")

    def test_rejects_trailing_whitespace_description(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("fix: thing ")

    def test_rejects_empty_scope(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("fix(): thing")

    def test_rejects_multiline_title(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("fix: one\ntwo")


class TestConventionalCommitValidation(unittest.TestCase):
    def test_level_mapping(self) -> None:
        self.assertEqual(ConventionalCommit("feat", None, "x").level, BumpLevel.MINOR)
        self.assertEqual(ConventionalCommit("perf", None, "x").level, BumpLevel.PATCH)
        self.assertEqual(ConventionalCommit("docs", None, "x").level, BumpLevel.NONE)
        self.assertEqual(ConventionalCommit("docs", None, "x", True).level, BumpLevel.MAJOR)

    def test_rejects_bad_type_field(self) -> None:
        with self.assertRaises(TypeError):
            ConventionalCommit(["feat"], None, "x")  # type: ignore[arg-type]

    def test_rejects_invalid_type_value(self) -> None:
        with self.assertRaises(ValueError):
            ConventionalCommit("Feat", None, "x")

    def test_rejects_bad_scope_type(self) -> None:
        with self.assertRaises(TypeError):
            ConventionalCommit("fix", 3, "x")  # type: ignore[arg-type]

    def test_rejects_bad_breaking_type(self) -> None:
        with self.assertRaises(TypeError):
            ConventionalCommit("fix", None, "x", 1)  # type: ignore[arg-type]

    def test_rejects_bad_description(self) -> None:
        with self.assertRaises(ValueError):
            ConventionalCommit("fix", None, "")


class TestComputeBump(unittest.TestCase):
    def test_empty_commits_leave_version_unchanged(self) -> None:
        result = compute_bump("1.2.3", [])
        self.assertEqual(result, BumpResult(BumpLevel.NONE, Version(1, 2, 3), ()))

    def test_only_non_releasable_commits(self) -> None:
        result = compute_bump("1.2.3", ["docs: readme", "chore: deps", "ci: fix"])
        self.assertEqual(result.level, BumpLevel.NONE)
        self.assertEqual(str(result.version), "1.2.3")
        self.assertEqual(result.contributing, ())

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(str(compute_bump("1.2.3", ["fix: x"]).version), "1.2.4")

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(str(compute_bump("1.2.3", ["perf: x"]).version), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(str(compute_bump("1.2.3", ["feat: x"]).version), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(str(compute_bump("1.2.3", ["fix!: x"]).version), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commit = parse_commit("refactor: x", "BREAKING CHANGE: gone")
        self.assertEqual(str(compute_bump("1.2.3", [commit]).version), "2.0.0")

    def test_highest_level_wins(self) -> None:
        result = compute_bump("1.2.3", ["fix: a", "feat: b", "docs: c"])
        self.assertEqual(result.level, BumpLevel.MINOR)
        self.assertEqual(str(result.version), "1.3.0")

    def test_order_independent(self) -> None:
        a = compute_bump("1.0.0", ["fix: a", "feat(x): b", "fix!: c"])
        b = compute_bump("1.0.0", ["fix!: c", "fix: a", "feat(x): b"])
        self.assertEqual(a, b)

    def test_contributing_is_sorted_and_excludes_noop_types(self) -> None:
        result = compute_bump("1.0.0", ["fix: b", "docs: z", "feat: a"])
        self.assertEqual(result.contributing, ("feat: a", "fix: b"))

    def test_accepts_parsed_commits_and_version_objects(self) -> None:
        result = compute_bump(Version(0, 1, 0), [ConventionalCommit("feat", None, "x")])
        self.assertEqual(str(result.version), "0.2.0")

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(str(compute_bump("1.0.0+meta", ["fix: x"]).version), "1.0.1")

    def test_zero_major_breaking(self) -> None:
        self.assertEqual(str(compute_bump("0.4.2", ["feat!: x"]).version), "1.0.0")

    def test_boundary_overflow_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_bump(f"{MAX_NUMERIC}.0.0", ["fix!: x"])

    def test_rejects_non_list_commits(self) -> None:
        with self.assertRaises(TypeError):
            compute_bump("1.0.0", "fix: x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compute_bump("1.0.0", None)  # type: ignore[arg-type]

    def test_rejects_non_string_item(self) -> None:
        with self.assertRaises(TypeError):
            compute_bump("1.0.0", [["fix: x"]])  # type: ignore[list-item]

    def test_rejects_malformed_title(self) -> None:
        with self.assertRaises(ValueError):
            compute_bump("1.0.0", ["fix: ok", "nonsense"])

    def test_rejects_bad_current_type(self) -> None:
        with self.assertRaises(TypeError):
            compute_bump(1, ["fix: x"])  # type: ignore[arg-type]

    def test_rejects_malformed_current(self) -> None:
        with self.assertRaises(ValueError):
            compute_bump("1.0", ["fix: x"])

    def test_rejects_wrong_commit_object(self) -> None:
        with self.assertRaises(TypeError):
            compute_bump("1.0.0", [3])  # type: ignore[list-item]


class TestPrerelease(unittest.TestCase):
    def test_new_prerelease_from_release(self) -> None:
        result = compute_bump("1.2.3", ["feat: x"], prerelease="rc")
        self.assertEqual(str(result.version), "1.3.0-rc.0")

    def test_same_tag_increments_counter(self) -> None:
        result = compute_bump("2.0.0-rc.1", ["fix: x"], prerelease="rc")
        self.assertEqual(str(result.version), "2.0.0-rc.2")

    def test_different_tag_restarts_counter(self) -> None:
        result = compute_bump("2.0.0-rc.1", ["fix: x"], prerelease="beta")
        self.assertEqual(str(result.version), "2.0.0-beta.0")

    def test_prerelease_patch_graduates_without_tag(self) -> None:
        self.assertEqual(str(compute_bump("1.2.3-rc.1", ["fix: x"]).version), "1.2.3")

    def test_prerelease_minor_with_zero_patch_graduates(self) -> None:
        self.assertEqual(str(compute_bump("1.2.0-rc.1", ["feat: x"]).version), "1.2.0")

    def test_prerelease_minor_with_nonzero_patch_bumps_minor(self) -> None:
        self.assertEqual(str(compute_bump("1.2.1-rc.1", ["feat: x"]).version), "1.3.0")

    def test_prerelease_major_with_zero_minor_patch_graduates(self) -> None:
        self.assertEqual(str(compute_bump("2.0.0-rc.1", ["fix!: x"]).version), "2.0.0")

    def test_prerelease_major_with_nonzero_minor_bumps_major(self) -> None:
        self.assertEqual(str(compute_bump("2.1.0-rc.1", ["fix!: x"]).version), "3.0.0")

    def test_numeric_counter_is_plain_integer(self) -> None:
        result = compute_bump("1.0.0-rc.9", ["fix: x"], prerelease="rc")
        self.assertEqual(str(result.version), "1.0.0-rc.10")

    def test_no_releasable_commits_ignores_prerelease(self) -> None:
        result = compute_bump("1.0.0", ["docs: x"], prerelease="rc")
        self.assertEqual(str(result.version), "1.0.0")

    def test_rejects_non_string_tag(self) -> None:
        with self.assertRaises(TypeError):
            compute_bump("1.0.0", ["fix: x"], prerelease=1)  # type: ignore[arg-type]

    def test_rejects_empty_tag(self) -> None:
        with self.assertRaises(ValueError):
            compute_bump("1.0.0", ["fix: x"], prerelease="")

    def test_rejects_numeric_tag(self) -> None:
        with self.assertRaises(ValueError):
            compute_bump("1.0.0", ["fix: x"], prerelease="1")

    def test_rejects_dotted_tag(self) -> None:
        with self.assertRaises(ValueError):
            compute_bump("1.0.0", ["fix: x"], prerelease="rc.1")

    def test_rejects_counter_overflow(self) -> None:
        with self.assertRaises(ValueError):
            compute_bump(f"1.0.0-rc.{MAX_NUMERIC}", ["fix: x"], prerelease="rc")


class TestSortVersions(unittest.TestCase):
    def test_precedence_order(self) -> None:
        raw = ["1.0.0", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta",
               "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "0.9.9"]
        ordered = [str(v) for v in sort_versions(raw)]
        self.assertEqual(ordered, [
            "0.9.9", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta",
            "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0",
        ])

    def test_numeric_identifiers_compare_numerically(self) -> None:
        ordered = [str(v) for v in sort_versions(["1.0.0-2", "1.0.0-10"])]
        self.assertEqual(ordered, ["1.0.0-2", "1.0.0-10"])

    def test_numeric_below_alphanumeric(self) -> None:
        ordered = [str(v) for v in sort_versions(["1.0.0-alpha", "1.0.0-1"])]
        self.assertEqual(ordered, ["1.0.0-1", "1.0.0-alpha"])

    def test_build_metadata_tie_break_is_deterministic(self) -> None:
        a = sort_versions(["1.0.0+b", "1.0.0+a"])
        b = sort_versions(["1.0.0+a", "1.0.0+b"])
        self.assertEqual(a, b)

    def test_empty_input(self) -> None:
        self.assertEqual(sort_versions([]), ())

    def test_rejects_non_list(self) -> None:
        with self.assertRaises(TypeError):
            sort_versions("1.0.0")  # type: ignore[arg-type]

    def test_rejects_bad_item(self) -> None:
        with self.assertRaises(TypeError):
            sort_versions([1])  # type: ignore[list-item]

    def test_rejects_malformed_item(self) -> None:
        with self.assertRaises(ValueError):
            sort_versions(["1.0.0", "x"])


if __name__ == "__main__":
    unittest.main()
