import dataclasses
import itertools
import unittest

from repo_ready.d29a_semver_bump_194 import (
    MAX_COMPONENT,
    BumpLevel,
    CommitTitleError,
    ConventionalCommit,
    SemVer,
    bump_level,
    next_version,
    parse_commit_title,
    parse_commit_titles,
)


class TestSemVerParse(unittest.TestCase):
    def test_parse_final(self) -> None:
        v = SemVer.parse("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch, v.prerelease), (1, 2, 3, ()))

    def test_parse_prerelease_and_build(self) -> None:
        v = SemVer.parse("1.0.0-alpha.1+build.5")
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(str(v), "1.0.0-alpha.1")

    def test_parse_zero(self) -> None:
        self.assertEqual(str(SemVer.parse("0.0.0")), "0.0.0")

    def test_parse_rejects_leading_zero_component(self) -> None:
        with self.assertRaises(CommitTitleError):
            SemVer.parse("01.2.3")

    def test_parse_rejects_leading_zero_numeric_prerelease(self) -> None:
        with self.assertRaises(CommitTitleError):
            SemVer.parse("1.2.3-rc.01")

    def test_parse_rejects_leading_v(self) -> None:
        with self.assertRaises(CommitTitleError):
            SemVer.parse("v1.2.3")

    def test_parse_rejects_incomplete(self) -> None:
        with self.assertRaises(CommitTitleError):
            SemVer.parse("1.2")

    def test_parse_rejects_empty_string(self) -> None:
        with self.assertRaises(CommitTitleError):
            SemVer.parse("")

    def test_parse_rejects_non_str(self) -> None:
        for bad in (None, 123, b"1.2.3", ["1.2.3"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                SemVer.parse(bad)

    def test_parse_rejects_huge_component(self) -> None:
        with self.assertRaises(ValueError):
            SemVer.parse(f"{MAX_COMPONENT + 1}.0.0")

    def test_parse_accepts_max_component(self) -> None:
        self.assertEqual(SemVer.parse(f"{MAX_COMPONENT}.0.0").major, MAX_COMPONENT)


class TestSemVerConstruction(unittest.TestCase):
    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SemVer(-1, 0, 0)

    def test_bool_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)

    def test_float_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1.0, 0, 0)

    def test_component_above_max_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SemVer(0, MAX_COMPONENT + 1, 0)

    def test_prerelease_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, ["rc", "1"])

    def test_prerelease_identifier_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, (1,))

    def test_prerelease_identifier_invalid_chars(self) -> None:
        with self.assertRaises(CommitTitleError):
            SemVer(1, 0, 0, ("rc.1",))

    def test_prerelease_identifier_empty(self) -> None:
        with self.assertRaises(CommitTitleError):
            SemVer(1, 0, 0, ("",))

    def test_prerelease_numeric_leading_zero(self) -> None:
        with self.assertRaises(CommitTitleError):
            SemVer(1, 0, 0, ("01",))

    def test_str_roundtrip(self) -> None:
        for text in ("0.0.1", "10.20.30", "1.0.0-rc.1", "2.0.0-0.3.7", "1.0.0-x-y.z"):
            with self.subTest(text=text):
                self.assertEqual(str(SemVer.parse(text)), text)


class TestSemVerOrdering(unittest.TestCase):
    def test_spec_example_order(self) -> None:
        # SemVer 2.0.0 section 11 example.
        order = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
        ]
        versions = [SemVer.parse(t) for t in order]
        self.assertEqual(sorted(reversed(versions)), versions)
        for lower, higher in zip(versions, versions[1:]):
            self.assertLess(lower, higher)

    def test_numeric_identifiers_compare_numerically(self) -> None:
        self.assertLess(SemVer.parse("1.0.0-2"), SemVer.parse("1.0.0-10"))

    def test_numeric_lower_than_alphanumeric(self) -> None:
        self.assertLess(SemVer.parse("1.0.0-9"), SemVer.parse("1.0.0-a"))

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(SemVer.parse("1.0.0+a"), SemVer.parse("1.0.0+b"))
        self.assertEqual(hash(SemVer.parse("1.0.0+a")), hash(SemVer.parse("1.0.0+b")))

    def test_major_dominates(self) -> None:
        self.assertLess(SemVer.parse("1.9.9"), SemVer.parse("2.0.0-0"))

    def test_compare_with_non_semver_is_not_implemented(self) -> None:
        self.assertNotEqual(SemVer(1, 0, 0), "1.0.0")
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0) < "1.0.0"  # noqa: B015

    def test_dataclass_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            SemVer(1, 0, 0).major = 2  # type: ignore[misc]


class TestParseCommitTitle(unittest.TestCase):
    def test_simple_feat(self) -> None:
        c = parse_commit_title("feat: add thing")
        self.assertEqual(c, ConventionalCommit("feat", None, "add thing", False))

    def test_scope(self) -> None:
        c = parse_commit_title("fix(parser): handle empty")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.type, "fix")

    def test_breaking_bang(self) -> None:
        self.assertTrue(parse_commit_title("refactor(api)!: remove v1").breaking)

    def test_breaking_bang_without_scope(self) -> None:
        self.assertTrue(parse_commit_title("docs!: rewrite").breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: x").type, "feat")

    def test_description_with_colon_kept(self) -> None:
        self.assertEqual(parse_commit_title("fix: a: b").description, "a: b")

    def test_non_str_rejected(self) -> None:
        for bad in (None, 1, b"feat: x", ["feat: x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit_title(bad)

    def test_malformed_titles_rejected(self) -> None:
        bad_titles = [
            "",
            "just a sentence",
            "feat add thing",
            "feat:add thing",
            "feat: ",
            "feat:  leading space",
            "feat: trailing space ",
            "feat(): empty scope",
            "1feat: starts with digit",
            "feat(a)(b): double scope",
            "feat: line\nbreak",
            "feat: cr\rhere",
            "-feat: x",
        ]
        for title in bad_titles:
            with self.subTest(title=title), self.assertRaises(CommitTitleError):
                parse_commit_title(title)

    def test_commit_dataclass_validates_fields(self) -> None:
        with self.assertRaises(CommitTitleError):
            ConventionalCommit("", None, "x", False)
        with self.assertRaises(CommitTitleError):
            ConventionalCommit("feat", "", "x", False)
        with self.assertRaises(CommitTitleError):
            ConventionalCommit("feat", None, "", False)
        with self.assertRaises(TypeError):
            ConventionalCommit("feat", None, "x", 1)
        with self.assertRaises(TypeError):
            ConventionalCommit(["feat"], None, "x", False)  # type: ignore[arg-type]


class TestParseCommitTitles(unittest.TestCase):
    def test_keeps_input_order(self) -> None:
        parsed = parse_commit_titles(["fix: a", "feat: b", "docs: c"])
        self.assertEqual([c.type for c in parsed], ["fix", "feat", "docs"])

    def test_empty_input(self) -> None:
        self.assertEqual(parse_commit_titles([]), ())

    def test_tuple_input(self) -> None:
        self.assertEqual(len(parse_commit_titles(("fix: a",))), 1)

    def test_strict_raises_on_malformed(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_titles(["fix: a", "Merge branch 'x'"])

    def test_non_strict_skips_malformed(self) -> None:
        parsed = parse_commit_titles(["fix: a", "Merge branch 'x'", "feat: b"], strict=False)
        self.assertEqual([c.type for c in parsed], ["fix", "feat"])

    def test_string_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_titles("fix: a")

    def test_bytes_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_titles(b"fix: a")

    def test_mapping_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_titles({"fix: a": 1})

    def test_none_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_titles(None)

    def test_non_iterable_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_titles(42)

    def test_non_str_item_rejected_even_when_not_strict(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_titles(["fix: a", ["feat: b"]], strict=False)

    def test_strict_must_be_bool(self) -> None:
        for bad in (None, 0, 1, "yes"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit_titles([], strict=bad)  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_rules_per_type(self) -> None:
        cases = {
            "feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "perf: x": BumpLevel.PATCH,
            "feat!: x": BumpLevel.MAJOR,
            "docs: x": None,
            "chore: x": None,
            "ci(build): x": None,
            "docs!: x": BumpLevel.MAJOR,
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(bump_level(parse_commit_titles([title])), expected)

    def test_empty_gives_none(self) -> None:
        self.assertIsNone(bump_level([]))

    def test_highest_wins(self) -> None:
        commits = parse_commit_titles(["fix: a", "feat: b", "fix!: c"])
        self.assertEqual(bump_level(commits), BumpLevel.MAJOR)

    def test_order_independent(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        expected = bump_level(parse_commit_titles(titles))
        for perm in itertools.permutations(titles):
            with self.subTest(perm=perm):
                self.assertEqual(bump_level(parse_commit_titles(perm)), expected)

    def test_rejects_non_commit_items(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(["feat: x"])

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_empty_titles_return_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", []))

    def test_no_releasable_titles_return_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["docs: x", "chore: y"]))

    def test_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: x"])), "1.2.4")

    def test_minor_resets_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a", "feat: b"])), "1.3.0")

    def test_major_resets_minor_and_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat!: a", "fix: b"])), "2.0.0")

    def test_accepts_semver_object(self) -> None:
        self.assertEqual(str(next_version(SemVer(0, 4, 1), ["feat: x"])), "0.5.0")

    def test_zero_major_breaking_goes_to_one(self) -> None:
        self.assertEqual(str(next_version("0.9.0", ["fix!: x"])), "1.0.0")

    def test_max_boundary_overflow_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version(f"{MAX_COMPONENT}.0.0", ["feat!: x"])

    def test_max_boundary_ok(self) -> None:
        self.assertEqual(
            str(next_version(f"0.{MAX_COMPONENT - 1}.0", ["feat: x"])),
            f"0.{MAX_COMPONENT}.0",
        )

    def test_invalid_current_string(self) -> None:
        with self.assertRaises(CommitTitleError):
            next_version("v1.2.3", ["fix: x"])

    def test_invalid_current_type(self) -> None:
        for bad in (None, 1, (1, 2, 3)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_version(bad, ["fix: x"])  # type: ignore[arg-type]

    def test_malformed_title_strict(self) -> None:
        with self.assertRaises(CommitTitleError):
            next_version("1.0.0", ["fix: x", "nope"])

    def test_malformed_title_non_strict_is_skipped(self) -> None:
        self.assertEqual(str(next_version("1.0.0", ["fix: x", "nope"], strict=False)), "1.0.1")

    def test_titles_must_be_iterable_of_str(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: x")
        with self.assertRaises(TypeError):
            next_version("1.0.0", [None])

    def test_strict_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: x"], strict=None)  # type: ignore[arg-type]

    def test_prerelease_must_be_valid(self) -> None:
        for bad in ("", "rc.1", 1, "01"):
            with self.subTest(bad=bad), self.assertRaises((TypeError, CommitTitleError)):
                next_version("1.0.0", ["fix: x"], prerelease=bad)  # type: ignore[arg-type]

    def test_prerelease_from_final(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: x"], prerelease="rc")), "1.3.0-rc.1")

    def test_prerelease_counter_increments(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.1", ["fix: x"], prerelease="rc")), "1.3.0-rc.2"
        )

    def test_prerelease_tag_change_restarts_counter(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-beta.4", ["fix: x"], prerelease="rc")), "1.3.0-rc.1"
        )

    def test_prerelease_without_counter_starts_at_one(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc", ["fix: x"], prerelease="rc")), "1.3.0-rc.1"
        )

    def test_prerelease_bump_core_when_changing(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.2", ["feat!: x"], prerelease="rc")), "2.0.0-rc.1"
        )

    def test_release_from_prerelease_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.1", ["fix: x"])), "1.2.3")

    def test_release_from_prerelease_minor_with_zero_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", ["feat: x"])), "1.2.0")

    def test_release_from_prerelease_minor_nonzero_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.1", ["feat: x"])), "1.3.0")

    def test_release_from_prerelease_major(self) -> None:
        self.assertEqual(str(next_version("2.0.0-rc.1", ["feat!: x"])), "2.0.0")

    def test_release_from_prerelease_major_nonzero_minor(self) -> None:
        self.assertEqual(str(next_version("1.1.0-rc.1", ["fix!: x"])), "2.0.0")

    def test_prerelease_with_no_bump_is_none(self) -> None:
        self.assertIsNone(next_version("1.0.0", ["docs: x"], prerelease="rc"))

    def test_result_is_semver(self) -> None:
        self.assertIsInstance(next_version("1.0.0", ["fix: x"]), SemVer)

    def test_result_is_deterministic_across_orders(self) -> None:
        titles = ["fix: a", "feat: b", "chore: c", "fix!: d"]
        results = {str(next_version("1.0.0", perm)) for perm in itertools.permutations(titles)}
        self.assertEqual(results, {"2.0.0"})


if __name__ == "__main__":
    unittest.main()
