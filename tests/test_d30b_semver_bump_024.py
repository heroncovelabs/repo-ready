import unittest

from repo_ready.d30b_semver_bump_024 import (
    BumpAnalysis,
    ConventionalTitle,
    SemverBumpError,
    Version,
    analyze_titles,
    bump_level,
    next_version,
    parse_conventional_title,
    parse_version,
)


class TestParseVersion(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_prerelease_identifiers_are_split(self) -> None:
        self.assertEqual(parse_version("1.0.0-alpha.1").prerelease, ("alpha", "1"))

    def test_zero_is_allowed_everywhere(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))

    def test_large_numbers_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.0").major, big)

    def test_leading_zero_rejected(self) -> None:
        for text in ("01.0.0", "1.02.0", "1.0.03"):
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_leading_zero_prerelease_number_rejected(self) -> None:
        for text in ("1.0.0-01", "1.0.0-rc.01"):
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_all_digit_prerelease_identifier_with_hyphen_is_allowed(self) -> None:
        self.assertEqual(parse_version("1.0.0-0-1").prerelease, ("0-1",))

    def test_v_prefix_and_missing_parts_rejected(self) -> None:
        for text in ("v1.0.0", "1.0", "1", "1.0.0.0", "", " 1.0.0", "1.0.0 ", "1.0.0-", "1.0.0-a..b"):
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_trailing_newline_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0.0\n")

    def test_build_metadata_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0.0+build.1")

    def test_non_string_is_type_error(self) -> None:
        for value in (None, 1, 1.0, ["1.0.0"], b"1.0.0"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)


class TestVersion(unittest.TestCase):
    def test_bool_component_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Version(True, 0, 0)

    def test_float_component_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 2.0, 0)

    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(0, -1, 0)

    def test_prerelease_must_be_sequence_of_str(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, prerelease="rc.1")
        with self.assertRaises(TypeError):
            Version(1, 0, 0, prerelease=(1,))

    def test_invalid_prerelease_identifier_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, prerelease=("rc_1",))

    def test_list_prerelease_is_normalised_to_tuple(self) -> None:
        self.assertEqual(Version(1, 0, 0, prerelease=["rc", "1"]).prerelease, ("rc", "1"))

    def test_str_round_trip(self) -> None:
        for text in ("0.0.0", "1.2.3", "2.0.0-rc.1", "1.0.0-alpha.beta.11"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_release_is_greater_than_its_prerelease(self) -> None:
        self.assertLess(parse_version("1.0.0-rc.1"), parse_version("1.0.0"))

    def test_semver_precedence_chain(self) -> None:
        chain = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
            "1.0.1",
            "1.1.0",
            "2.0.0",
        ]
        versions = [parse_version(t) for t in chain]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_numeric_identifiers_compare_as_integers(self) -> None:
        self.assertLess(parse_version("1.0.0-2"), parse_version("1.0.0-10"))

    def test_numeric_identifier_lower_than_alphanumeric(self) -> None:
        self.assertLess(parse_version("1.0.0-9"), parse_version("1.0.0-a"))

    def test_comparison_with_non_version_is_not_supported(self) -> None:
        with self.assertRaises(TypeError):
            parse_version("1.0.0") < "1.0.1"  # noqa: B015

    def test_equality_is_by_value(self) -> None:
        self.assertEqual(parse_version("1.0.0"), Version(1, 0, 0, ()))
        self.assertNotEqual(parse_version("1.0.0"), parse_version("1.0.0-rc.1"))


class TestParseConventionalTitle(unittest.TestCase):
    def test_simple_feat(self) -> None:
        parsed = parse_conventional_title("feat: add exporter")
        self.assertEqual(parsed, ConventionalTitle("feat", None, False, "add exporter"))
        self.assertEqual(parsed.level, "minor")

    def test_scope_is_kept(self) -> None:
        parsed = parse_conventional_title("fix(api): handle null")
        self.assertEqual(parsed.scope, "api")
        self.assertEqual(parsed.level, "patch")

    def test_bang_marks_breaking_for_any_type(self) -> None:
        for title in ("feat!: x", "docs(readme)!: x", "chore!: x"):
            with self.subTest(title=title):
                self.assertEqual(parse_conventional_title(title).level, "major")

    def test_type_is_normalised_to_lowercase(self) -> None:
        self.assertEqual(parse_conventional_title("FEAT: x").type, "feat")

    def test_perf_is_patch_level(self) -> None:
        self.assertEqual(parse_conventional_title("perf: faster").level, "patch")

    def test_other_types_have_no_level(self) -> None:
        for title in ("docs: x", "chore: x", "refactor: x", "test: x"):
            with self.subTest(title=title):
                self.assertIsNone(parse_conventional_title(title).level)

    def test_non_conventional_text_returns_none(self) -> None:
        for title in (
            "Update readme",
            "feat add x",
            "feat:x",
            "feat:  x",
            "feat(): x",
            "feat: ",
            "feat: x ",
            " feat: x",
            "feat: x\nbody",
            "1feat: x",
        ):
            with self.subTest(title=title):
                self.assertIsNone(parse_conventional_title(title))

    def test_empty_or_blank_title_is_error(self) -> None:
        for title in ("", "   ", "\t"):
            with self.subTest(title=repr(title)), self.assertRaises(SemverBumpError):
                parse_conventional_title(title)

    def test_non_string_title_is_type_error(self) -> None:
        for value in (None, 3, ["feat: x"], b"feat: x"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_conventional_title(value)


class TestAnalyzeTitles(unittest.TestCase):
    def test_empty_input_has_no_level(self) -> None:
        self.assertEqual(analyze_titles([]), BumpAnalysis(None, (), ()))

    def test_highest_level_wins(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b", "docs: c"]), "minor")
        self.assertEqual(bump_level(["fix: a", "feat!: b", "feat: c"]), "major")

    def test_order_does_not_change_level(self) -> None:
        titles = ["fix: a", "feat: b", "chore!: c", "perf: d"]
        self.assertEqual(bump_level(titles), bump_level(list(reversed(titles))))

    def test_ignored_titles_keep_input_order(self) -> None:
        result = analyze_titles(["zeta", "fix: a", "Alpha", "feat: b", "beta"])
        self.assertEqual(result.ignored, ("zeta", "Alpha", "beta"))
        self.assertEqual([c.type for c in result.commits], ["fix", "feat"])

    def test_no_releasable_commits_gives_none(self) -> None:
        self.assertIsNone(bump_level(["docs: a", "ci: b"]))

    def test_generator_input_is_accepted(self) -> None:
        self.assertEqual(bump_level(t for t in ["fix: a"]), "patch")

    def test_bare_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            analyze_titles("fix: a")
        with self.assertRaises(TypeError):
            bump_level(b"fix: a")

    def test_non_iterable_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            analyze_titles(None)
        with self.assertRaises(TypeError):
            analyze_titles(42)

    def test_non_string_record_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            analyze_titles(["fix: a", ["feat: b"]])

    def test_empty_record_is_error(self) -> None:
        with self.assertRaises(SemverBumpError):
            analyze_titles(["fix: a", ""])


class TestNextVersion(unittest.TestCase):
    def test_patch_bump(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a"])), "1.2.4")

    def test_minor_bump_resets_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a", "fix: b"])), "1.3.0")

    def test_major_bump_resets_minor_and_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat!: a"])), "2.0.0")

    def test_breaking_footer_marker_is_not_in_title_so_is_minor(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat(core): BREAKING CHANGE: x"])), "1.3.0")

    def test_zero_major_breaking_bumps_to_one(self) -> None:
        self.assertEqual(str(next_version("0.4.2", ["refactor!: x"])), "1.0.0")

    def test_zero_zero_boundary(self) -> None:
        self.assertEqual(str(next_version("0.0.0", ["fix: a"])), "0.0.1")

    def test_large_numbers_boundary(self) -> None:
        big = 10**20
        self.assertEqual(str(next_version(f"{big}.0.9", ["fix: a"])), f"{big}.0.10")

    def test_no_releasable_commits_gives_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["docs: a"]))
        self.assertIsNone(next_version("1.2.3", []))

    def test_accepts_version_object(self) -> None:
        self.assertEqual(str(next_version(Version(1, 2, 3), ["fix: a"])), "1.2.4")

    def test_invalid_current_is_error(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("v1.2.3", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])

    def test_invalid_titles_are_error_even_without_bump(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["docs: a", ""])

    def test_release_from_prerelease_same_core(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", ["fix: a"])), "1.2.0")

    def test_minor_from_prerelease_with_zero_patch_keeps_core(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", ["feat: a"])), "1.2.0")

    def test_minor_from_prerelease_with_nonzero_patch_advances(self) -> None:
        self.assertEqual(str(next_version("1.2.1-rc.1", ["feat: a"])), "1.3.0")

    def test_major_from_prerelease_with_zero_minor_patch_keeps_core(self) -> None:
        self.assertEqual(str(next_version("2.0.0-rc.1", ["feat!: a"])), "2.0.0")

    def test_major_from_prerelease_with_nonzero_minor_advances(self) -> None:
        self.assertEqual(str(next_version("2.1.0-rc.1", ["feat!: a"])), "3.0.0")

    def test_prerelease_label_starts_at_one(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a"], "rc")), "1.3.0-rc.1")

    def test_prerelease_counter_increments_on_same_target(self) -> None:
        self.assertEqual(str(next_version("1.3.0-rc.1", ["fix: a"], "rc")), "1.3.0-rc.2")

    def test_prerelease_counter_resets_on_different_label(self) -> None:
        self.assertEqual(str(next_version("1.3.0-rc.4", ["fix: a"], "beta")), "1.3.0-beta.1")

    def test_prerelease_counter_resets_on_different_target(self) -> None:
        self.assertEqual(str(next_version("1.3.1-rc.4", ["feat: a"], "rc")), "1.4.0-rc.1")

    def test_multi_identifier_label(self) -> None:
        self.assertEqual(str(next_version("1.0.0", ["fix: a"], "beta.x")), "1.0.1-beta.x.1")
        self.assertEqual(str(next_version("1.0.1-beta.x.1", ["fix: a"], "beta.x")), "1.0.1-beta.x.2")

    def test_no_releasable_commits_with_label_gives_none(self) -> None:
        self.assertIsNone(next_version("1.0.0", ["docs: a"], "rc"))

    def test_label_with_trailing_number_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], "rc.1")

    def test_invalid_label_rejected(self) -> None:
        for label in ("", "rc..x", "rc_x", " rc", "rc "):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], label)

    def test_non_string_label_is_type_error(self) -> None:
        for label in (1, ["rc"], b"rc", False):
            with self.subTest(label=label), self.assertRaises(TypeError):
                next_version("1.0.0", ["fix: a"], label)

    def test_result_independent_of_title_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c"]
        self.assertEqual(next_version("1.0.0", titles), next_version("1.0.0", reversed(titles)))


if __name__ == "__main__":
    unittest.main()
