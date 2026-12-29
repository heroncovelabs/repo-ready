import unittest

from repo_ready.d29a_semver_bump_024 import (
    BumpLevel,
    CommitTitleError,
    ConventionalCommit,
    SemverBumpError,
    Version,
    bump_level,
    bump_version,
    next_version,
    parse_commit_title,
    parse_version,
)


class TestParseVersion(unittest.TestCase):
    def test_plain_release(self) -> None:
        v = parse_version("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertEqual(v.prerelease, ())
        self.assertEqual(v.build, ())
        self.assertFalse(v.is_prerelease)

    def test_prerelease_and_build_are_split(self) -> None:
        v = parse_version("1.0.0-alpha.1+exp.sha.5114f85")
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(v.build, ("exp", "sha", "5114f85"))
        self.assertTrue(v.is_prerelease)

    def test_zero_components_are_allowed(self) -> None:
        self.assertEqual(parse_version("0.0.0").core, (0, 0, 0))

    def test_large_component_is_exact(self) -> None:
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.0").major, big)

    def test_round_trip_str(self) -> None:
        for text in ["0.0.1", "1.2.3-rc.1", "1.2.3+build.7", "1.2.3-beta+x"]:
            self.assertEqual(str(parse_version(text)), text)

    def test_leading_zero_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("01.2.3")

    def test_leading_zero_numeric_prerelease_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2.3-01")

    def test_missing_component_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2")

    def test_v_prefix_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("v1.2.3")

    def test_surrounding_whitespace_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version(" 1.2.3")
        with self.assertRaises(SemverBumpError):
            parse_version("1.2.3\n")

    def test_empty_string_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("")

    def test_empty_prerelease_identifier_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2.3-alpha..1")

    def test_non_string_is_type_error(self) -> None:
        for bad in [None, 123, (1, 2, 3), ["1.2.3"], b"1.2.3"]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_version(bad)

    def test_oversized_component_string_is_semver_error(self) -> None:
        # Python refuses to convert very long digit strings to int; that must
        # surface as the documented error, not a bare ValueError.
        with self.assertRaises(SemverBumpError):
            parse_version("1" * 5000 + ".0.0")


class TestVersionValidation(unittest.TestCase):
    def test_negative_component_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)

    def test_bool_component_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Version(True, 0, 0)

    def test_float_component_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Version(1.0, 0, 0)

    def test_list_prerelease_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, prerelease=["alpha"])  # type: ignore[arg-type]

    def test_non_str_prerelease_identifier_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, prerelease=(1,))  # type: ignore[arg-type]

    def test_invalid_prerelease_identifier_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, prerelease=("bad id",))

    def test_list_build_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, build=["x"])  # type: ignore[arg-type]

    def test_invalid_build_identifier_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, build=("a.b",))


class TestVersionOrdering(unittest.TestCase):
    def test_spec_example_precedence(self) -> None:
        # Example from SemVer 2.0.0 section 11.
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
        versions = [parse_version(t) for t in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_numeric_compared_as_integers(self) -> None:
        self.assertLess(parse_version("1.0.0-2"), parse_version("1.0.0-10"))

    def test_numeric_identifier_lower_than_alphanumeric(self) -> None:
        self.assertLess(parse_version("1.0.0-9"), parse_version("1.0.0-a"))

    def test_build_metadata_ignored_for_equality(self) -> None:
        self.assertEqual(parse_version("1.0.0+a"), parse_version("1.0.0+b"))
        self.assertEqual(hash(parse_version("1.0.0+a")), hash(parse_version("1.0.0+b")))

    def test_ordering_against_non_version_is_not_implemented(self) -> None:
        with self.assertRaises(TypeError):
            _ = parse_version("1.0.0") < "1.0.1"  # type: ignore[operator]

    def test_le_ge_gt(self) -> None:
        a, b = parse_version("1.0.0-rc.1"), parse_version("1.0.0")
        self.assertTrue(a <= b)
        self.assertTrue(b >= a)
        self.assertTrue(b > a)
        self.assertFalse(a > b)


class TestParseCommitTitle(unittest.TestCase):
    def test_plain_feat(self) -> None:
        c = parse_commit_title("feat: add exporter")
        self.assertEqual(c, ConventionalCommit("feat", None, False, "add exporter"))

    def test_scope_is_kept(self) -> None:
        c = parse_commit_title("fix(parser): handle empty input")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.type, "fix")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit_title("refactor(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: x").type, "feat")

    def test_missing_space_after_colon_is_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("feat:x")

    def test_missing_colon_is_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("feat add x")

    def test_empty_description_is_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("feat: ")

    def test_whitespace_description_is_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("feat:    ")

    def test_empty_scope_is_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("feat(): x")

    def test_blank_scope_is_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("feat( ): x")

    def test_empty_title_is_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("")

    def test_newline_is_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("feat: a\nfix: b")

    def test_carriage_return_is_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("feat: a\rb")

    def test_tab_is_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("feat:\tx")

    def test_surrounding_whitespace_is_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title(" feat: x")
        with self.assertRaises(CommitTitleError):
            parse_commit_title("feat: x ")

    def test_non_string_is_type_error(self) -> None:
        for bad in [None, 1, ["feat: x"], ("feat", "x")]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit_title(bad)

    def test_digits_in_type_are_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("v2: x")

    def test_commit_title_error_is_semver_error(self) -> None:
        self.assertTrue(issubclass(CommitTitleError, SemverBumpError))
        self.assertTrue(issubclass(SemverBumpError, ValueError))


class TestBumpLevel(unittest.TestCase):
    def test_empty_input_has_no_level(self) -> None:
        self.assertIsNone(bump_level([]))

    def test_non_releasing_types_have_no_level(self) -> None:
        self.assertIsNone(bump_level(["docs: readme", "chore: deps", "ci: cache", "test: x"]))

    def test_fix_and_perf_are_patch(self) -> None:
        self.assertIs(bump_level(["fix: a"]), BumpLevel.PATCH)
        self.assertIs(bump_level(["perf: a"]), BumpLevel.PATCH)

    def test_feat_is_minor(self) -> None:
        self.assertIs(bump_level(["feat: a"]), BumpLevel.MINOR)

    def test_breaking_is_major_for_any_type(self) -> None:
        self.assertIs(bump_level(["chore!: drop python 3.8"]), BumpLevel.MAJOR)
        self.assertIs(bump_level(["docs(api)!: rename"]), BumpLevel.MAJOR)

    def test_highest_level_wins(self) -> None:
        self.assertIs(bump_level(["fix: a", "feat: b", "docs: c"]), BumpLevel.MINOR)
        self.assertIs(bump_level(["feat: a", "fix!: b"]), BumpLevel.MAJOR)

    def test_order_does_not_matter(self) -> None:
        titles = ["fix: a", "feat: b", "chore!: c"]
        self.assertIs(bump_level(titles), bump_level(list(reversed(titles))))

    def test_malformed_title_is_error_even_after_breaking(self) -> None:
        with self.assertRaises(CommitTitleError):
            bump_level(["feat!: ok", "not a title"])

    def test_accepts_generator(self) -> None:
        self.assertIs(bump_level(t for t in ["fix: a"]), BumpLevel.PATCH)

    def test_string_instead_of_iterable_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("feat: a")  # type: ignore[arg-type]

    def test_bytes_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(b"feat: a")  # type: ignore[arg-type]

    def test_non_iterable_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(42)  # type: ignore[arg-type]

    def test_non_string_element_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(["feat: a", ["fix: b"]])  # type: ignore[list-item]

    def test_none_element_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_level([None])  # type: ignore[list-item]

    def test_bump_level_rank_order(self) -> None:
        self.assertLess(BumpLevel.PATCH.rank, BumpLevel.MINOR.rank)
        self.assertLess(BumpLevel.MINOR.rank, BumpLevel.MAJOR.rank)


class TestBumpVersion(unittest.TestCase):
    def test_patch_minor_major_on_release(self) -> None:
        self.assertEqual(str(bump_version("1.2.3", BumpLevel.PATCH)), "1.2.4")
        self.assertEqual(str(bump_version("1.2.3", BumpLevel.MINOR)), "1.3.0")
        self.assertEqual(str(bump_version("1.2.3", BumpLevel.MAJOR)), "2.0.0")

    def test_zero_major_minor_bump_still_follows_rules(self) -> None:
        self.assertEqual(str(bump_version("0.0.0", BumpLevel.PATCH)), "0.0.1")
        self.assertEqual(str(bump_version("0.9.9", BumpLevel.MINOR)), "0.10.0")

    def test_large_boundary_values(self) -> None:
        big = 10**20
        self.assertEqual(str(bump_version(f"{big}.{big}.{big}", BumpLevel.PATCH)), f"{big}.{big}.{big + 1}")

    def test_none_level_returns_current_unchanged(self) -> None:
        self.assertEqual(str(bump_version("1.2.3-rc.1+b", None)), "1.2.3-rc.1+b")

    def test_accepts_version_object(self) -> None:
        self.assertEqual(str(bump_version(Version(1, 2, 3), BumpLevel.PATCH)), "1.2.4")

    def test_build_metadata_dropped_on_bump(self) -> None:
        self.assertEqual(str(bump_version("1.2.3+meta", BumpLevel.PATCH)), "1.2.4")

    def test_prerelease_patch_bump_drops_prerelease(self) -> None:
        self.assertEqual(str(bump_version("1.2.3-rc.1", BumpLevel.PATCH)), "1.2.3")

    def test_prerelease_minor_bump_from_zero_patch_drops_prerelease(self) -> None:
        self.assertEqual(str(bump_version("1.2.0-rc.1", BumpLevel.MINOR)), "1.2.0")

    def test_prerelease_minor_bump_from_nonzero_patch_advances_minor(self) -> None:
        self.assertEqual(str(bump_version("1.2.3-rc.1", BumpLevel.MINOR)), "1.3.0")

    def test_prerelease_major_bump_from_one_zero_zero_drops_prerelease(self) -> None:
        self.assertEqual(str(bump_version("2.0.0-rc.1", BumpLevel.MAJOR)), "2.0.0")

    def test_prerelease_major_bump_otherwise_advances_major(self) -> None:
        self.assertEqual(str(bump_version("1.2.0-rc.1", BumpLevel.MAJOR)), "2.0.0")

    def test_start_prerelease_line(self) -> None:
        self.assertEqual(str(bump_version("1.2.3", BumpLevel.MINOR, prerelease="rc")), "1.3.0-rc.1")

    def test_advance_existing_prerelease_counter(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-rc.1", BumpLevel.PATCH, prerelease="rc")), "1.3.0-rc.2")

    def test_different_label_restarts_counter(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-beta.4", BumpLevel.PATCH, prerelease="rc")), "1.3.0-rc.1")

    def test_counter_not_advanced_when_core_moves(self) -> None:
        self.assertEqual(str(bump_version("1.2.3-rc.5", BumpLevel.MINOR, prerelease="rc")), "1.3.0-rc.1")

    def test_label_without_counter_restarts(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-rc", BumpLevel.PATCH, prerelease="rc")), "1.3.0-rc.1")

    def test_dotted_label(self) -> None:
        self.assertEqual(str(bump_version("1.2.3", BumpLevel.PATCH, prerelease="beta.x")), "1.2.4-beta.x.1")

    def test_counter_increments_for_dotted_label(self) -> None:
        self.assertEqual(
            str(bump_version("1.2.4-beta.x.1", BumpLevel.PATCH, prerelease="beta.x")),
            "1.2.4-beta.x.2",
        )

    def test_invalid_level_type_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_version("1.2.3", "patch")  # type: ignore[arg-type]

    def test_invalid_current_type_is_type_error(self) -> None:
        for bad in [None, 1, ("1", "2", "3")]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                bump_version(bad, BumpLevel.PATCH)  # type: ignore[arg-type]

    def test_invalid_current_string_is_semver_error(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_version("1.2", BumpLevel.PATCH)

    def test_prerelease_label_type_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_version("1.2.3", BumpLevel.PATCH, prerelease=1)  # type: ignore[arg-type]

    def test_prerelease_label_list_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bump_version("1.2.3", BumpLevel.PATCH, prerelease=["rc"])  # type: ignore[arg-type]

    def test_empty_prerelease_label_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_version("1.2.3", BumpLevel.PATCH, prerelease="")

    def test_numeric_prerelease_label_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_version("1.2.3", BumpLevel.PATCH, prerelease="1")

    def test_prerelease_label_with_bad_chars_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_version("1.2.3", BumpLevel.PATCH, prerelease="rc 1")

    def test_prerelease_label_with_empty_part_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_version("1.2.3", BumpLevel.PATCH, prerelease="rc..x")

    def test_none_level_still_validates_label(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_version("1.2.3", None, prerelease="bad label")


class TestNextVersion(unittest.TestCase):
    def test_feat_and_fix_bump_minor(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a", "fix(x): b"])), "1.3.0")

    def test_fix_only_bumps_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a"])), "1.2.4")

    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a", "fix!: b"])), "2.0.0")

    def test_empty_input_returns_current(self) -> None:
        self.assertEqual(str(next_version("1.2.3", [])), "1.2.3")

    def test_no_releasable_titles_returns_current(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["docs: x", "ci: y"])), "1.2.3")

    def test_no_releasable_titles_keeps_build_metadata(self) -> None:
        self.assertEqual(str(next_version("1.2.3+b", ["docs: x"])), "1.2.3+b")

    def test_prerelease_release_from_fix(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.2", ["fix: a"])), "1.2.3")

    def test_prerelease_label_applied(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a"], prerelease="rc")), "1.3.0-rc.1")

    def test_prerelease_label_with_no_releasable_titles_is_current(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["docs: a"], prerelease="rc")), "1.2.3")

    def test_accepts_version_object(self) -> None:
        self.assertEqual(str(next_version(Version(0, 1, 0), ["feat: a"])), "0.2.0")

    def test_is_deterministic_across_orderings(self) -> None:
        titles = ["fix: a", "feat(x): b", "docs: c", "perf: d"]
        results = {str(next_version("2.0.0", perm)) for perm in (titles, titles[::-1], titles[1:] + titles[:1])}
        self.assertEqual(results, {"2.1.0"})

    def test_invalid_title_is_error(self) -> None:
        with self.assertRaises(CommitTitleError):
            next_version("1.2.3", ["feat:x"])

    def test_invalid_current_type_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["feat: a"])  # type: ignore[arg-type]

    def test_invalid_titles_type_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", "feat: a")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
