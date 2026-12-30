import dataclasses
import unittest

from repo_ready.d30b_semver_bump_064 import (
    BumpLevel,
    BumpResult,
    ConventionalCommit,
    SemverBumpError,
    next_version,
    parse_commit_title,
    parse_version,
)


class TestParseCommitTitle(unittest.TestCase):
    def test_plain_feat(self) -> None:
        commit = parse_commit_title("feat: add export")
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "add export")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.level, BumpLevel.MINOR)

    def test_scope_is_captured(self) -> None:
        commit = parse_commit_title("fix(api/v2): handle empty body")
        self.assertEqual(commit.scope, "api/v2")
        self.assertEqual(commit.level, BumpLevel.PATCH)

    def test_perf_is_patch(self) -> None:
        self.assertEqual(parse_commit_title("perf: cache lookups").level, BumpLevel.PATCH)

    def test_bang_marks_breaking_on_any_type(self) -> None:
        commit = parse_commit_title("chore(deps)!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.level, BumpLevel.MAJOR)

    def test_bang_without_scope(self) -> None:
        self.assertTrue(parse_commit_title("feat!: new api").breaking)

    def test_non_bumping_types(self) -> None:
        for title in ("docs: readme", "chore: tidy", "ci: pin action", "refactor(x): y"):
            with self.subTest(title=title):
                self.assertEqual(parse_commit_title(title).level, BumpLevel.NONE)

    def test_type_case_does_not_change_level(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: loud").level, BumpLevel.MINOR)

    def test_raw_is_kept(self) -> None:
        self.assertEqual(parse_commit_title("fix: x").raw, "fix: x")

    def test_commit_is_frozen(self) -> None:
        commit = parse_commit_title("fix: x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            commit.type = "feat"  # type: ignore[misc]
        self.assertIsInstance(commit, ConventionalCommit)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"fix: x", ["fix: x"], ("fix: x",)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_commit_title(value)  # type: ignore[arg-type]

    def test_rejects_malformed_titles(self) -> None:
        bad = [
            "",
            "   ",
            "fix",
            "fix:",
            "fix: ",
            "fix:x",
            "fix:  ",
            "Merge branch 'main'",
            ": no type",
            "1fix: number first",
            "fix(): empty scope",
            "fix(a)(b): double scope",
            "fix: line\nbreak",
            "fix: carriage\r",
            "fix!!: double bang",
            "fix: ok\n",
            "fix (scope): space before scope",
        ]
        for title in bad:
            with self.subTest(title=title):
                with self.assertRaises(SemverBumpError):
                    parse_commit_title(title)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SemverBumpError, ValueError))


class TestParseVersion(unittest.TestCase):
    def test_core_only(self) -> None:
        v = parse_version("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch, v.pre), (1, 2, 3, None))

    def test_prerelease_and_build(self) -> None:
        v = parse_version("1.0.0-rc.1+build.5")
        self.assertEqual(v.pre, "rc.1")

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_version("0.0.0").core, (0, 0, 0))

    def test_large_numbers_are_exact(self) -> None:
        big = 10**30
        v = parse_version(f"{big}.0.{big}")
        self.assertEqual(v.major, big)
        self.assertEqual(v.patch, big)

    def test_rejects_invalid_versions(self) -> None:
        bad = [
            "",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "1.2.-3",
            "1.2.3-",
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3+",
            "1.2.3+a..b",
            "1.2.3\n",
            " 1.2.3",
            "1.2.3 ",
            "a.b.c",
            "١.2.3",
        ]
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(SemverBumpError):
                    parse_version(value)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, (1, 2, 3), b"1.2.3"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_version(value)  # type: ignore[arg-type]


class TestNextVersionBumps(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        r = next_version("1.2.3", ["fix: a"])
        self.assertEqual(r.next_version, "1.2.4")
        self.assertEqual(r.level, BumpLevel.PATCH)

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a"]).next_version, "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        r = next_version("1.2.3", ["fix!: a"])
        self.assertEqual(r.next_version, "2.0.0")
        self.assertEqual(r.level, BumpLevel.MAJOR)

    def test_breaking_beats_feat(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["feat: a", "feat!: b", "fix: c"]).next_version,
            "2.0.0",
        )

    def test_feat_beats_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]).next_version, "1.3.0")

    def test_order_does_not_matter(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c", "chore: d"]
        forward = next_version("0.4.0", titles)
        backward = next_version("0.4.0", list(reversed(titles)))
        self.assertEqual(forward.next_version, backward.next_version)
        self.assertEqual(forward.next_version, "0.5.0")

    def test_commits_keep_input_order(self) -> None:
        r = next_version("1.0.0", ["fix: b", "feat: a"])
        self.assertEqual([c.raw for c in r.commits], ["fix: b", "feat: a"])

    def test_zero_major_breaking_is_major(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: x"]).next_version, "1.0.0")

    def test_non_bumping_only_returns_none(self) -> None:
        r = next_version("1.2.3", ["docs: a", "chore: b"])
        self.assertIsNone(r.next_version)
        self.assertEqual(r.level, BumpLevel.NONE)
        self.assertEqual(r.current, "1.2.3")

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(next_version("1.2.3+meta", ["fix: a"]).next_version, "1.2.4")

    def test_result_is_frozen_dataclass(self) -> None:
        r = next_version("1.0.0", ["fix: a"])
        self.assertIsInstance(r, BumpResult)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.next_version = "9.9.9"  # type: ignore[misc]

    def test_big_version_numbers(self) -> None:
        big = 10**30
        self.assertEqual(
            next_version(f"{big}.5.7", ["feat: a"]).next_version, f"{big}.6.0"
        )


class TestNextVersionEmptyAndBoundaries(unittest.TestCase):
    def test_empty_list_yields_no_release(self) -> None:
        r = next_version("1.0.0", [])
        self.assertIsNone(r.next_version)
        self.assertEqual(r.commits, ())
        self.assertEqual(r.skipped, ())

    def test_empty_tuple_yields_no_release(self) -> None:
        self.assertIsNone(next_version("1.0.0", ()).next_version)

    def test_empty_list_with_prerelease_yields_no_release(self) -> None:
        self.assertIsNone(next_version("1.0.0", [], prerelease="rc").next_version)

    def test_none_level_with_prerelease_yields_no_release(self) -> None:
        self.assertIsNone(next_version("1.0.0-rc.1", ["docs: x"]).next_version)

    def test_rejects_string_as_titles(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]

    def test_rejects_set_as_titles(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", {"fix: a"})  # type: ignore[arg-type]

    def test_rejects_none_as_titles(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", None)  # type: ignore[arg-type]

    def test_rejects_non_string_item_with_index(self) -> None:
        with self.assertRaisesRegex(TypeError, "index 1"):
            next_version("1.0.0", ["fix: a", ["feat: b"]])  # type: ignore[list-item]

    def test_non_string_item_rejected_even_when_not_strict(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", [None], strict=False)  # type: ignore[list-item]

    def test_rejects_non_string_current(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_rejects_invalid_current(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0", ["fix: a"])

    def test_rejects_non_bool_strict(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], strict=1)  # type: ignore[arg-type]


class TestMalformedRecords(unittest.TestCase):
    def test_strict_raises_on_malformed_title(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "Merge branch 'x'"])

    def test_non_strict_skips_and_reports(self) -> None:
        r = next_version(
            "1.0.0", ["fix: a", "Merge branch 'x'", "", "feat: b"], strict=False
        )
        self.assertEqual(r.next_version, "1.1.0")
        self.assertEqual(r.skipped, ("Merge branch 'x'", ""))
        self.assertEqual(len(r.commits), 2)

    def test_non_strict_all_malformed_yields_no_release(self) -> None:
        r = next_version("1.0.0", ["nope", "also nope"], strict=False)
        self.assertIsNone(r.next_version)
        self.assertEqual(r.skipped, ("nope", "also nope"))


class TestPrerelease(unittest.TestCase):
    def test_new_prerelease_from_release(self) -> None:
        r = next_version("1.2.3", ["feat: a"], prerelease="rc")
        self.assertEqual(r.next_version, "1.3.0-rc.1")

    def test_prerelease_from_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"], prerelease="beta").next_version, "1.2.4-beta.1")

    def test_prerelease_from_breaking(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: a"], prerelease="rc").next_version, "2.0.0-rc.1")

    def test_same_label_same_target_increments(self) -> None:
        r = next_version("1.3.0-rc.2", ["feat: more"], prerelease="rc")
        self.assertEqual(r.next_version, "1.3.0-rc.3")

    def test_different_label_restarts(self) -> None:
        r = next_version("1.3.0-beta.4", ["feat: more"], prerelease="rc")
        self.assertEqual(r.next_version, "1.3.0-rc.1")

    def test_unparseable_prerelease_restarts(self) -> None:
        r = next_version("1.3.0-alpha", ["feat: more"], prerelease="rc")
        self.assertEqual(r.next_version, "1.3.0-rc.1")

    def test_same_label_rc1_continues(self) -> None:
        r = next_version("1.3.0-rc.1", ["feat: x"], prerelease="rc")
        self.assertEqual(r.next_version, "1.3.0-rc.2")

    def test_rejects_invalid_label(self) -> None:
        for label in ("", "1rc", "rc.1", "r c", "rc\n", "-rc", "é"):
            with self.subTest(label=label):
                with self.assertRaises(SemverBumpError):
                    next_version("1.0.0", ["fix: a"], prerelease=label)

    def test_rejects_non_string_label(self) -> None:
        for label in (0, False, ["rc"], b"rc"):
            with self.subTest(label=label):
                with self.assertRaises(TypeError):
                    next_version("1.0.0", ["fix: a"], prerelease=label)  # type: ignore[arg-type]

    def test_empty_label_is_error_not_none(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], prerelease="")


class TestPrereleasePromotion(unittest.TestCase):
    def test_breaking_promotes_major_prerelease(self) -> None:
        self.assertEqual(next_version("1.0.0-rc.1", ["feat!: x"]).next_version, "1.0.0")

    def test_breaking_on_minor_prerelease_bumps(self) -> None:
        self.assertEqual(next_version("1.1.0-rc.1", ["feat!: x"]).next_version, "2.0.0")

    def test_breaking_on_patch_prerelease_bumps(self) -> None:
        self.assertEqual(next_version("1.0.1-rc.1", ["fix!: x"]).next_version, "2.0.0")

    def test_feat_promotes_minor_prerelease(self) -> None:
        self.assertEqual(next_version("1.2.0-rc.1", ["feat: x"]).next_version, "1.2.0")

    def test_feat_on_patch_prerelease_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.1-rc.1", ["feat: x"]).next_version, "1.3.0")

    def test_fix_finalizes_prerelease(self) -> None:
        self.assertEqual(next_version("1.2.1-rc.3", ["fix: x"]).next_version, "1.2.1")

    def test_promotion_ignores_build_metadata(self) -> None:
        self.assertEqual(next_version("1.2.0-rc.1+b.7", ["feat: x"]).next_version, "1.2.0")

    def test_promoted_prerelease_label_continues(self) -> None:
        r = next_version("1.2.0-rc.1", ["feat: x"], prerelease="rc")
        self.assertEqual(r.next_version, "1.2.0-rc.2")

    def test_promotion_without_prerelease_drops_label(self) -> None:
        self.assertEqual(next_version("2.0.0-beta.9", ["fix!: x"]).next_version, "2.0.0")


if __name__ == "__main__":
    unittest.main()
