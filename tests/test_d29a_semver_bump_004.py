import unittest

from repo_ready.d29a_semver_bump_004 import (
    MAX_COMPONENT,
    BumpLevel,
    CommitParseError,
    ConventionalCommit,
    SemverBumpError,
    Version,
    VersionError,
    bump_level_for_commit,
    bump_level_for_titles,
    compare_versions,
    next_version,
    parse_commit_title,
    parse_version,
    semver_bump,
)


class TestParseVersion(unittest.TestCase):
    def test_core_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_prerelease_and_build(self) -> None:
        version = parse_version("1.0.0-rc.1+build.5")
        self.assertEqual(version.prerelease, ("rc", "1"))
        self.assertEqual(version.build, ("build", "5"))
        self.assertEqual(str(version), "1.0.0-rc.1+build.5")

    def test_zero_components_allowed(self) -> None:
        self.assertEqual(parse_version("0.0.0").core, (0, 0, 0))

    def test_max_component_boundary(self) -> None:
        text = f"{MAX_COMPONENT}.0.0"
        self.assertEqual(parse_version(text).major, MAX_COMPONENT)

    def test_component_above_max_rejected(self) -> None:
        with self.assertRaises(VersionError):
            parse_version(f"{MAX_COMPONENT + 1}.0.0")

    def test_huge_component_rejected_without_overflow(self) -> None:
        with self.assertRaises(VersionError):
            parse_version("9" * 5000 + ".0.0")

    def test_leading_zero_component_rejected(self) -> None:
        with self.assertRaises(VersionError):
            parse_version("01.2.3")

    def test_leading_zero_numeric_prerelease_rejected(self) -> None:
        with self.assertRaises(VersionError):
            parse_version("1.0.0-01")

    def test_trailing_newline_rejected(self) -> None:
        with self.assertRaises(VersionError):
            parse_version("1.2.3\n")

    def test_malformed_versions_rejected(self) -> None:
        for text in ["", "1.2", "1.2.3.4", "v1.2.3", "1.2.x", "1.2.3-", "1.2.3-a..b", " 1.2.3", "1.2.3+"]:
            with self.subTest(text=text):
                with self.assertRaises(VersionError):
                    parse_version(text)

    def test_non_string_rejected_with_type_error(self) -> None:
        for value in [None, 123, ["1.2.3"], b"1.2.3"]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_version(value)


class TestVersionValidation(unittest.TestCase):
    def test_bool_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Version(True, 0, 0)

    def test_float_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Version(1.0, 0, 0)  # type: ignore[arg-type]

    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(VersionError):
            Version(-1, 0, 0)

    def test_prerelease_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]

    def test_prerelease_identifier_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, prerelease=(["rc"],))  # type: ignore[arg-type]

    def test_invalid_prerelease_identifier_rejected(self) -> None:
        with self.assertRaises(VersionError):
            Version(1, 0, 0, prerelease=("rc.1",))

    def test_build_identifier_leading_zero_allowed(self) -> None:
        self.assertEqual(str(Version(1, 0, 0, build=("007",))), "1.0.0+007")


class TestCompareVersions(unittest.TestCase):
    def test_core_ordering(self) -> None:
        self.assertEqual(compare_versions(Version(1, 0, 0), Version(2, 0, 0)), -1)
        self.assertEqual(compare_versions(Version(1, 2, 0), Version(1, 1, 9)), 1)

    def test_prerelease_is_lower_than_release(self) -> None:
        self.assertEqual(compare_versions(parse_version("1.0.0-rc.1"), parse_version("1.0.0")), -1)

    def test_spec_example_precedence_chain(self) -> None:
        chain = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
        ]
        versions = [parse_version(text) for text in chain]
        for lower, higher in zip(versions, versions[1:]):
            with self.subTest(lower=str(lower), higher=str(higher)):
                self.assertEqual(compare_versions(lower, higher), -1)
                self.assertEqual(compare_versions(higher, lower), 1)

    def test_numeric_identifiers_compare_numerically(self) -> None:
        self.assertEqual(compare_versions(parse_version("1.0.0-2"), parse_version("1.0.0-10")), -1)

    def test_numeric_identifier_lower_than_alphanumeric(self) -> None:
        self.assertEqual(compare_versions(parse_version("1.0.0-1"), parse_version("1.0.0-a")), -1)

    def test_huge_numeric_identifiers_compare_without_int_conversion(self) -> None:
        small = Version(1, 0, 0, prerelease=("9" * 5000,))
        large = Version(1, 0, 0, prerelease=("1" + "0" * 5000,))
        self.assertEqual(compare_versions(small, large), -1)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(compare_versions(parse_version("1.0.0+a"), parse_version("1.0.0+b")), 0)

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compare_versions("1.0.0", Version(1, 0, 0))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compare_versions(Version(1, 0, 0), None)  # type: ignore[arg-type]


class TestParseCommitTitle(unittest.TestCase):
    def test_plain_type(self) -> None:
        commit = parse_commit_title("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit(type="fix", description="handle empty input"))

    def test_scope_and_breaking_bang(self) -> None:
        commit = parse_commit_title("feat(api)!: drop v1 routes")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.type, "feat")

    def test_non_ascii_description_allowed(self) -> None:
        self.assertEqual(parse_commit_title("docs: naïve ✓").description, "naïve ✓")

    def test_malformed_titles_rejected(self) -> None:
        bad = [
            "",
            "Feat: upper case type",
            "feat:no space",
            "feat:  two spaces",
            "feat: ",
            "feat: trailing ",
            "feat(): empty scope",
            "feat(api)! : space before colon",
            "feat: line one\nline two",
            "feat: ok\n",
            "just a sentence",
            "feat(api: unclosed scope",
            "fe-at: hyphen",
        ]
        for title in bad:
            with self.subTest(title=title):
                with self.assertRaises(CommitParseError):
                    parse_commit_title(title)

    def test_non_string_title_rejected_with_type_error(self) -> None:
        for value in [None, 1, ["feat: x"], b"feat: x"]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_commit_title(value)


class TestConventionalCommitValidation(unittest.TestCase):
    def test_invalid_type_rejected(self) -> None:
        with self.assertRaises(CommitParseError):
            ConventionalCommit(type="Feat", description="x")

    def test_empty_description_rejected(self) -> None:
        with self.assertRaises(CommitParseError):
            ConventionalCommit(type="feat", description="")

    def test_empty_scope_rejected(self) -> None:
        with self.assertRaises(CommitParseError):
            ConventionalCommit(type="feat", description="x", scope="")

    def test_breaking_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            ConventionalCommit(type="feat", description="x", breaking=1)  # type: ignore[arg-type]


class TestBumpLevels(unittest.TestCase):
    def test_per_type_levels(self) -> None:
        cases = {
            "feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "perf: x": BumpLevel.PATCH,
            "feat!: x": BumpLevel.MAJOR,
            "docs: x": BumpLevel.NONE,
            "chore: x": BumpLevel.NONE,
            "ci: x": BumpLevel.NONE,
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(bump_level_for_commit(parse_commit_title(title)), expected)

    def test_highest_level_wins(self) -> None:
        self.assertEqual(bump_level_for_titles(["fix: a", "feat: b", "docs: c"]), BumpLevel.MINOR)
        self.assertEqual(bump_level_for_titles(["feat: a", "fix!: b"]), BumpLevel.MAJOR)

    def test_empty_input_is_none(self) -> None:
        self.assertIs(bump_level_for_titles([]), BumpLevel.NONE)

    def test_generator_input_accepted(self) -> None:
        self.assertIs(bump_level_for_titles(t for t in ["fix: a"]), BumpLevel.PATCH)

    def test_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            bump_level_for_titles("feat: x")

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            bump_level_for_titles(None)  # type: ignore[arg-type]

    def test_malformed_record_in_batch_rejected(self) -> None:
        with self.assertRaises(CommitParseError):
            bump_level_for_titles(["feat: ok", "not conventional"])

    def test_non_string_record_in_batch_rejected(self) -> None:
        with self.assertRaises(TypeError):
            bump_level_for_titles(["feat: ok", ["fix: nested"]])  # type: ignore[list-item]

    def test_bump_level_for_commit_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            bump_level_for_commit("feat: x")  # type: ignore[arg-type]


class TestNextVersionStable(unittest.TestCase):
    def test_patch_minor_major(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(semver_bump("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(semver_bump("1.2.3", ["feat!: a"]), "2.0.0")

    def test_major_resets_minor_and_patch(self) -> None:
        self.assertEqual(semver_bump("1.9.9", ["feat(core)!: rework"]), "2.0.0")

    def test_zero_major_breaking_goes_to_one(self) -> None:
        self.assertEqual(semver_bump("0.4.2", ["fix!: x"]), "1.0.0")

    def test_no_releasable_commits_returns_none(self) -> None:
        self.assertIsNone(semver_bump("1.2.3", ["docs: readme", "chore: deps"]))
        self.assertIsNone(semver_bump("1.2.3", []))

    def test_accepts_version_object(self) -> None:
        self.assertEqual(str(next_version(Version(1, 2, 3), ["feat: x"])), "1.3.0")

    def test_build_metadata_dropped_on_bump(self) -> None:
        self.assertEqual(semver_bump("1.2.3+meta", ["fix: x"]), "1.2.4")

    def test_max_boundary_bump_raises(self) -> None:
        with self.assertRaises(VersionError):
            semver_bump(f"{MAX_COMPONENT}.0.0", ["feat!: x"])

    def test_max_boundary_below_limit_ok(self) -> None:
        self.assertEqual(semver_bump(f"1.{MAX_COMPONENT - 1}.0", ["feat: x"]), f"1.{MAX_COMPONENT}.0")


class TestNextVersionPrerelease(unittest.TestCase):
    def test_start_prerelease_from_stable(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["feat: x"], prerelease="rc"), "1.3.0-rc.1")

    def test_increment_same_prerelease_line(self) -> None:
        self.assertEqual(semver_bump("1.3.0-rc.1", ["fix: x"], prerelease="rc"), "1.3.0-rc.2")

    def test_prerelease_with_new_breaking_change_moves_core(self) -> None:
        self.assertEqual(semver_bump("1.3.0-rc.1", ["feat!: x"], prerelease="rc"), "2.0.0-rc.1")

    def test_switching_identifier_restarts_counter(self) -> None:
        self.assertEqual(semver_bump("1.3.0-rc.4", ["fix: x"], prerelease="beta"), "1.3.0-beta.1")

    def test_prerelease_without_releasable_commits_is_none(self) -> None:
        self.assertIsNone(semver_bump("1.2.3", ["docs: x"], prerelease="rc"))

    def test_non_numeric_suffix_starts_new_counter(self) -> None:
        self.assertEqual(semver_bump("1.3.0-rc", ["fix: x"], prerelease="rc"), "1.3.0-rc.1")

    def test_prerelease_counter_boundary(self) -> None:
        with self.assertRaises(VersionError):
            semver_bump(f"1.0.0-rc.{MAX_COMPONENT}", ["fix: x"], prerelease="rc")

    def test_finalise_prerelease(self) -> None:
        self.assertEqual(semver_bump("1.3.0-rc.2", ["fix: x"]), "1.3.0")
        self.assertEqual(semver_bump("1.3.0-rc.2", []), "1.3.0")

    def test_finalise_prerelease_with_major_change(self) -> None:
        self.assertEqual(semver_bump("1.3.0-rc.2", ["feat!: x"]), "2.0.0")

    def test_finalise_x0_0_prerelease_with_major_change(self) -> None:
        self.assertEqual(semver_bump("2.0.0-rc.1", ["feat!: x"]), "2.0.0")

    def test_invalid_prerelease_identifier_rejected(self) -> None:
        for value in ["", "rc.1", "01", "a b", "rc!"]:
            with self.subTest(value=value):
                with self.assertRaises(VersionError):
                    semver_bump("1.0.0", ["fix: x"], prerelease=value)

    def test_prerelease_wrong_type_rejected(self) -> None:
        for value in [1, b"rc", ["rc"], False]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    semver_bump("1.0.0", ["fix: x"], prerelease=value)  # type: ignore[arg-type]


class TestNextVersionInputValidation(unittest.TestCase):
    def test_wrong_current_type_rejected(self) -> None:
        for value in [None, 1, ("1", 0, 0)]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    next_version(value, ["fix: x"])  # type: ignore[arg-type]

    def test_malformed_current_rejected(self) -> None:
        with self.assertRaises(VersionError):
            semver_bump("", ["fix: x"])

    def test_malformed_title_rejected(self) -> None:
        with self.assertRaises(CommitParseError):
            semver_bump("1.0.0", ["fix: x", "oops"])

    def test_titles_not_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            semver_bump("1.0.0", "fix: x")

    def test_errors_are_semver_bump_errors(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("nope", [])
        with self.assertRaises(ValueError):
            semver_bump("1.0.0", ["nope"])

    def test_result_is_deterministic_for_reordered_titles(self) -> None:
        first = semver_bump("1.0.0", ["fix: a", "feat: b", "docs: c"])
        second = semver_bump("1.0.0", ["docs: c", "feat: b", "fix: a"])
        self.assertEqual(first, second)
        self.assertEqual(first, "1.1.0")


if __name__ == "__main__":
    unittest.main()
