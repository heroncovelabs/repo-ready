import itertools
import unittest

from repo_ready.d28f_semver_bump_064 import (
    LEVELS,
    BumpResult,
    ConventionalTitle,
    SemVer,
    SemverBumpError,
    next_version,
    parse_conventional_title,
)


class TestSemVerParse(unittest.TestCase):
    def test_parses_core_version(self) -> None:
        version = SemVer.parse("1.2.3")
        self.assertEqual((version.major, version.minor, version.patch), (1, 2, 3))
        self.assertEqual(version.prerelease, ())
        self.assertEqual(version.build, ())

    def test_parses_zero_components(self) -> None:
        self.assertEqual(SemVer.parse("0.0.0").core, (0, 0, 0))

    def test_parses_prerelease_and_build(self) -> None:
        version = SemVer.parse("1.0.0-alpha.1+build.5")
        self.assertEqual(version.prerelease, ("alpha", "1"))
        self.assertEqual(version.build, ("build", "5"))

    def test_str_round_trips(self) -> None:
        text = "2.0.1-rc.2.x-y+meta.7"
        self.assertEqual(str(SemVer.parse(text)), text)

    def test_str_of_core_version(self) -> None:
        self.assertEqual(str(SemVer(3, 4, 5)), "3.4.5")

    def test_rejects_leading_zero_in_core(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer.parse("01.2.3")

    def test_rejects_leading_zero_in_numeric_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer.parse("1.0.0-01")

    def test_rejects_v_prefix(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer.parse("v1.2.3")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer.parse("1.2")

    def test_rejects_extra_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer.parse("1.2.3.4")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer.parse("1.2.3\n")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer.parse("")

    def test_rejects_blank_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer.parse("   ")

    def test_rejects_surrounding_whitespace(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer.parse(" 1.2.3")

    def test_rejects_empty_prerelease_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer.parse("1.2.3-rc..1")

    def test_rejects_non_string_input(self) -> None:
        for bad in (123, None, b"1.2.3", ["1.2.3"], (1, 2, 3)):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                SemVer.parse(bad)  # type: ignore[arg-type]

    def test_accepts_huge_component(self) -> None:
        version = SemVer.parse("99999999999999999999999999.0.0")
        self.assertEqual(version.major, 99999999999999999999999999)


class TestSemVerConstruction(unittest.TestCase):
    def test_rejects_bool_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)  # type: ignore[arg-type]

    def test_rejects_float_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1.0, 0, 0)  # type: ignore[arg-type]

    def test_rejects_negative_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(0, -1, 0)

    def test_rejects_list_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, ["rc"])  # type: ignore[arg-type]

    def test_rejects_non_string_prerelease_item(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, (1,))  # type: ignore[arg-type]

    def test_rejects_invalid_prerelease_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1, 0, 0, ("rc!",))

    def test_rejects_invalid_build_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1, 0, 0, (), ("",))


class TestParseConventionalTitle(unittest.TestCase):
    def test_parses_type_and_description(self) -> None:
        title = parse_conventional_title("feat: add export")
        self.assertEqual(title, ConventionalTitle("feat", None, False, "add export"))

    def test_parses_scope(self) -> None:
        title = parse_conventional_title("fix(parser): handle empty input")
        self.assertIsNotNone(title)
        assert title is not None
        self.assertEqual(title.scope, "parser")
        self.assertEqual(title.type, "fix")

    def test_parses_bang_marker(self) -> None:
        title = parse_conventional_title("refactor(api)!: drop v1 endpoints")
        assert title is not None
        self.assertTrue(title.breaking)

    def test_non_conventional_text_returns_none(self) -> None:
        self.assertIsNone(parse_conventional_title("Update README"))

    def test_uppercase_type_returns_none(self) -> None:
        self.assertIsNone(parse_conventional_title("FEAT: add export"))

    def test_empty_scope_returns_none(self) -> None:
        self.assertIsNone(parse_conventional_title("feat(): add export"))

    def test_nested_parentheses_in_scope_returns_none(self) -> None:
        self.assertIsNone(parse_conventional_title("feat(a(b)): add export"))

    def test_missing_space_after_colon_returns_none(self) -> None:
        self.assertIsNone(parse_conventional_title("feat:add export"))

    def test_missing_description_returns_none(self) -> None:
        self.assertIsNone(parse_conventional_title("feat:"))

    def test_padded_scope_returns_none(self) -> None:
        self.assertIsNone(parse_conventional_title("feat( api ): add export"))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_conventional_title(["feat: x"])  # type: ignore[arg-type]

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_conventional_title("")

    def test_rejects_trailing_space(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_conventional_title("feat: add export ")

    def test_rejects_embedded_newline(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_conventional_title("feat: add\nexport")

    def test_rejects_control_character(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_conventional_title("feat: add\x00export")

    def test_level_mapping(self) -> None:
        cases = {
            "feat: x": "minor",
            "feat!: x": "major",
            "fix: x": "patch",
            "perf: x": "patch",
            "docs: x": "none",
            "chore: x": "none",
        }
        for text, level in cases.items():
            with self.subTest(title=text):
                title = parse_conventional_title(text)
                assert title is not None
                self.assertEqual(title.level, level)


class TestNextVersionBasics(unittest.TestCase):
    def test_no_titles_keeps_version(self) -> None:
        result = next_version("1.2.3", [])
        self.assertIsInstance(result, BumpResult)
        self.assertEqual(result.level, "none")
        self.assertEqual(str(result.next), "1.2.3")
        self.assertEqual(result.changes, ())
        self.assertEqual(result.ignored, ())

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: x"]).next), "1.2.4")

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["perf: x"]).next), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: x"]).next), "1.3.0")

    def test_breaking_bumps_major_and_resets_lower(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix!: x"]).next), "2.0.0")

    def test_breaking_feat_is_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: x"]).level, "major")

    def test_highest_level_wins(self) -> None:
        result = next_version("1.2.3", ["fix: a", "feat: b", "fix: c"])
        self.assertEqual(result.level, "minor")
        self.assertEqual(str(result.next), "1.3.0")

    def test_none_level_titles_do_not_bump(self) -> None:
        result = next_version("1.2.3", ["docs: a", "chore: b"])
        self.assertEqual(result.level, "none")
        self.assertEqual(str(result.next), "1.2.3")

    def test_from_zero_version(self) -> None:
        self.assertEqual(str(next_version("0.0.0", ["feat: x"]).next), "0.1.0")

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(str(next_version("1.2.3+ci.9", ["fix: x"]).next), "1.2.4")

    def test_build_metadata_dropped_when_nothing_bumps(self) -> None:
        self.assertEqual(str(next_version("1.2.3+ci.9", []).next), "1.2.3")

    def test_huge_version_boundary(self) -> None:
        big = 10**30
        result = next_version(f"{big}.5.5", ["feat!: x"])
        self.assertEqual(str(result.next), f"{big + 1}.0.0")

    def test_semver_instance_accepted(self) -> None:
        self.assertEqual(str(next_version(SemVer(2, 0, 0), ["fix: x"]).next), "2.0.1")

    def test_generator_titles_accepted(self) -> None:
        titles = (t for t in ["fix: a", "feat: b"])
        self.assertEqual(str(next_version("1.0.0", titles).next), "1.1.0")


class TestNextVersionIgnoredAndOrdering(unittest.TestCase):
    def test_non_conventional_titles_are_ignored_in_input_order(self) -> None:
        result = next_version("1.0.0", ["Update README", "fix: a", "WIP", "docs: b"])
        self.assertEqual(result.ignored, ("Update README", "WIP"))
        self.assertEqual(str(result.next), "1.0.1")

    def test_duplicate_titles_are_all_recorded(self) -> None:
        result = next_version("1.0.0", ["fix: a", "fix: a"])
        self.assertEqual(len(result.changes), 2)

    def test_changes_sorted_highest_level_first(self) -> None:
        result = next_version("1.0.0", ["fix: a", "docs: c", "feat: b", "feat!: d"])
        self.assertEqual([c.level for c in result.changes], ["major", "minor", "patch", "none"])

    def test_output_is_independent_of_input_order(self) -> None:
        titles = ["fix(a): one", "feat: two", "chore: three", "fix!: four", "Random text"]
        expected = next_version("3.1.4", titles)
        for permutation in itertools.permutations(titles):
            with self.subTest(order=permutation):
                actual = next_version("3.1.4", list(permutation))
                self.assertEqual(actual.next, expected.next)
                self.assertEqual(actual.level, expected.level)
                self.assertEqual(actual.changes, expected.changes)

    def test_levels_constant_is_ordered(self) -> None:
        self.assertEqual(LEVELS, ("none", "patch", "minor", "major"))


class TestNextVersionPrerelease(unittest.TestCase):
    def test_breaking_release_of_major_prerelease(self) -> None:
        self.assertEqual(str(next_version("1.0.0-rc.1", ["feat!: x"]).next), "1.0.0")

    def test_breaking_after_major_prerelease_with_minor_is_next_major(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", ["fix!: x"]).next), "2.0.0")

    def test_feat_releases_minor_prerelease(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", ["feat: x"]).next), "1.2.0")

    def test_feat_after_patch_prerelease_bumps_minor(self) -> None:
        self.assertEqual(str(next_version("1.2.1-rc.1", ["feat: x"]).next), "1.3.0")

    def test_fix_releases_patch_prerelease(self) -> None:
        self.assertEqual(str(next_version("1.2.1-rc.1", ["fix: x"]).next), "1.2.1")

    def test_fix_on_minor_prerelease_releases_core(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", ["fix: x"]).next), "1.2.0")

    def test_none_level_keeps_prerelease(self) -> None:
        result = next_version("1.2.0-rc.1", ["docs: x"])
        self.assertEqual(str(result.next), "1.2.0-rc.1")

    def test_prerelease_label_on_release(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: x"], prerelease="rc").next), "1.2.4-rc.1")

    def test_prerelease_label_increments_same_core(self) -> None:
        self.assertEqual(str(next_version("1.2.4-rc.1", ["fix: x"], prerelease="rc").next), "1.2.4-rc.2")

    def test_prerelease_label_resets_for_new_core(self) -> None:
        self.assertEqual(str(next_version("1.2.4-rc.7", ["feat: x"], prerelease="rc").next), "1.3.0-rc.1")

    def test_prerelease_label_change_resets_counter(self) -> None:
        self.assertEqual(str(next_version("1.2.4-rc.3", ["fix: x"], prerelease="beta").next), "1.2.4-beta.1")

    def test_prerelease_label_with_no_bump_is_ignored(self) -> None:
        result = next_version("1.2.3", ["docs: x"], prerelease="rc")
        self.assertEqual(str(result.next), "1.2.3")

    def test_prerelease_label_on_breaking_major(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat!: x"], prerelease="alpha").next), "2.0.0-alpha.1")

    def test_prerelease_label_with_hyphen_accepted(self) -> None:
        self.assertEqual(str(next_version("1.0.0", ["fix: x"], prerelease="pre-rc").next), "1.0.1-pre-rc.1")

    def test_invalid_prerelease_labels_rejected(self) -> None:
        for bad in ("", " ", "1", "rc.1", "r c", "rc!", "01"):
            with self.subTest(label=bad), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: x"], prerelease=bad)

    def test_non_string_prerelease_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: x"], prerelease=3)  # type: ignore[arg-type]


class TestNextVersionValidation(unittest.TestCase):
    def test_none_current_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, [])  # type: ignore[arg-type]

    def test_non_version_current_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version((1, 2, 3), [])  # type: ignore[arg-type]

    def test_malformed_current_text_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2", [])

    def test_single_string_titles_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: x")  # type: ignore[arg-type]

    def test_bytes_titles_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", b"fix: x")  # type: ignore[arg-type]

    def test_none_titles_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", None)  # type: ignore[arg-type]

    def test_list_item_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: x", ["nested"]])  # type: ignore[list-item]

    def test_non_string_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", [None])  # type: ignore[list-item]

    def test_empty_title_record_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: x", ""])

    def test_blank_title_record_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["   "])

    def test_multiline_title_record_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a\nfeat: b"])


if __name__ == "__main__":
    unittest.main()
