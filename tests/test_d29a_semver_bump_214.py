import unittest

from repo_ready.d29a_semver_bump_214 import (
    Commit,
    ConventionalCommit,
    SemVer,
    SemverBumpError,
    compare_versions,
    next_version,
    parse_commit,
    parse_version,
)


class ParseVersionTests(unittest.TestCase):
    def test_plain_version(self) -> None:
        v = parse_version("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertEqual(v.prerelease, ())
        self.assertEqual(str(v), "1.2.3")

    def test_zero_version_is_valid(self) -> None:
        self.assertEqual(parse_version("0.0.0").core, (0, 0, 0))

    def test_prerelease_and_build(self) -> None:
        v = parse_version("1.0.0-rc.1+build.5")
        self.assertEqual(v.prerelease, ("rc", "1"))
        self.assertEqual(v.build, ("build", "5"))
        self.assertEqual(str(v), "1.0.0-rc.1+build.5")

    def test_build_ignored_for_equality(self) -> None:
        self.assertEqual(parse_version("1.0.0+a"), parse_version("1.0.0+b"))

    def test_large_components_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.0").major, big)

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("01.0.0")

    def test_rejects_leading_zero_numeric_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0.0-01")

    def test_rejects_v_prefix(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("v1.0.0")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("")

    def test_rejects_whitespace(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version(" 1.0.0")

    def test_rejects_non_ascii_digits(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("\u0661.0.0")

    def test_rejects_non_str(self) -> None:
        for bad in (None, 1, b"1.0.0", ["1.0.0"], (1, 0, 0)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_version(bad)


class SemVerDataclassTests(unittest.TestCase):
    def test_rejects_bool_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)

    def test_rejects_float_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1.0, 0, 0)

    def test_rejects_negative_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(0, -1, 0)

    def test_rejects_list_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, ["rc"])  # type: ignore[arg-type]

    def test_rejects_non_str_prerelease_item(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, (1,))  # type: ignore[arg-type]

    def test_rejects_invalid_prerelease_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1, 0, 0, ("rc!",))

    def test_rejects_leading_zero_prerelease_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1, 0, 0, ("00",))


class CompareVersionsTests(unittest.TestCase):
    def test_core_ordering(self) -> None:
        self.assertEqual(compare_versions("1.0.0", "2.0.0"), -1)
        self.assertEqual(compare_versions("1.10.0", "1.9.0"), 1)
        self.assertEqual(compare_versions("1.0.10", "1.0.9"), 1)

    def test_equal(self) -> None:
        self.assertEqual(compare_versions("1.2.3", SemVer(1, 2, 3)), 0)

    def test_prerelease_lower_than_release(self) -> None:
        self.assertEqual(compare_versions("1.0.0-alpha", "1.0.0"), -1)
        self.assertEqual(compare_versions("1.0.0", "1.0.0-alpha"), 1)

    def test_spec_example_chain(self) -> None:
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
        for lower, higher in zip(chain, chain[1:]):
            with self.subTest(lower=lower, higher=higher):
                self.assertEqual(compare_versions(lower, higher), -1)

    def test_numeric_identifier_lower_than_alpha(self) -> None:
        self.assertEqual(compare_versions("1.0.0-1", "1.0.0-alpha"), -1)

    def test_numeric_identifiers_compare_as_integers(self) -> None:
        self.assertEqual(compare_versions("1.0.0-2", "1.0.0-10"), -1)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(compare_versions("1.0.0+x", "1.0.0"), 0)

    def test_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            compare_versions("1.0.0", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compare_versions(["1.0.0"], "1.0.0")  # type: ignore[arg-type]


class ParseCommitTests(unittest.TestCase):
    def test_feat(self) -> None:
        c = parse_commit("feat: add thing")
        self.assertEqual(c, ConventionalCommit("feat", None, "add thing", False))
        self.assertEqual(c.level, "minor")

    def test_fix_with_scope(self) -> None:
        c = parse_commit("fix(api): handle nulls")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.level, "patch")

    def test_perf_is_patch(self) -> None:
        self.assertEqual(parse_commit("perf: faster").level, "patch")

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit("FEAT: x").type, "feat")

    def test_other_types_do_not_release(self) -> None:
        for title in ("docs: x", "chore: y", "ci(core): z", "refactor!: no"):
            with self.subTest(title=title):
                level = parse_commit(title).level
                self.assertEqual(level, "major" if "!" in title else None)

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("fix!: drop support")
        self.assertTrue(c.breaking)
        self.assertEqual(c.level, "major")

    def test_bang_with_scope(self) -> None:
        self.assertTrue(parse_commit("feat(core)!: rename").breaking)

    def test_breaking_footer_in_body(self) -> None:
        c = parse_commit(Commit("fix: thing", "details\n\nBREAKING CHANGE: api removed"))
        self.assertTrue(c.breaking)
        self.assertEqual(c.level, "major")

    def test_breaking_footer_hyphen_variant_with_crlf(self) -> None:
        c = parse_commit(Commit("chore: x", "a\r\nBREAKING-CHANGE: gone\r\n"))
        self.assertTrue(c.breaking)

    def test_breaking_footer_must_start_line(self) -> None:
        c = parse_commit(Commit("fix: x", "not BREAKING CHANGE: nope"))
        self.assertFalse(c.breaking)

    def test_breaking_footer_needs_text(self) -> None:
        c = parse_commit(Commit("fix: x", "BREAKING CHANGE:"))
        self.assertFalse(c.breaking)

    def test_malformed_titles(self) -> None:
        for title in (
            "",
            "Update readme",
            "feat add thing",
            "feat:add thing",
            "feat(): empty scope",
            "feat: ",
            "1feat: digits",
            " feat: leading space",
            "feat: trailing space ",
        ):
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit(title)

    def test_multiline_title_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Commit("feat: a\nfix: b")

    def test_wrong_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_commit(["feat: x"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Commit(title=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Commit("feat: x", body=None)  # type: ignore[arg-type]


class NextVersionTests(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), SemVer(1, 2, 4))

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a"]), SemVer(1, 3, 0))

    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), SemVer(2, 0, 0))

    def test_strongest_level_wins_regardless_of_order(self) -> None:
        a = ["fix: a", "feat: b", "fix: c"]
        b = list(reversed(a))
        self.assertEqual(next_version("1.2.3", a), SemVer(1, 3, 0))
        self.assertEqual(next_version("1.2.3", b), SemVer(1, 3, 0))

    def test_non_releasing_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "chore: b"]), SemVer(1, 2, 3))

    def test_empty_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), SemVer(1, 2, 3))
        self.assertEqual(next_version("1.2.3", ()), SemVer(1, 2, 3))

    def test_accepts_semver_instance(self) -> None:
        self.assertEqual(next_version(SemVer(0, 1, 0), ["fix: a"]), SemVer(0, 1, 1))

    def test_accepts_commit_objects(self) -> None:
        self.assertEqual(
            next_version("1.0.0", [Commit("fix: a", "BREAKING CHANGE: b")]),
            SemVer(2, 0, 0),
        )

    def test_zero_major_breaking_goes_to_one(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), SemVer(1, 0, 0))

    def test_build_metadata_dropped_on_bump(self) -> None:
        self.assertEqual(str(next_version("1.0.0+meta", ["fix: a"])), "1.0.1")

    def test_unchanged_result_keeps_prerelease(self) -> None:
        self.assertEqual(str(next_version("1.0.0-rc.1", ["docs: a"])), "1.0.0-rc.1")

    def test_prerelease_channel_new(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a"], prerelease="beta")), "1.3.0-beta.0")

    def test_prerelease_channel_increments(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-beta.0", ["fix: a"], prerelease="beta")),
            "1.3.0-beta.1",
        )

    def test_prerelease_channel_switch_resets_counter(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-beta.4", ["fix: a"], prerelease="rc")),
            "1.3.0-rc.0",
        )

    def test_prerelease_to_release_on_pending_core(self) -> None:
        self.assertEqual(str(next_version("2.0.0-rc.1", ["feat!: a"])), "2.0.0")
        self.assertEqual(str(next_version("1.3.0-rc.2", ["feat: a"])), "1.3.0")
        self.assertEqual(str(next_version("1.3.2-rc.2", ["fix: a"])), "1.3.2")

    def test_prerelease_needing_higher_core_bumps(self) -> None:
        self.assertEqual(str(next_version("1.3.0-rc.1", ["feat!: a"])), "2.0.0")
        self.assertEqual(str(next_version("1.3.2-rc.1", ["feat: a"])), "1.4.0")
        self.assertEqual(str(next_version("1.3.2-rc.1", ["feat!: a"])), "2.0.0")
        self.assertEqual(str(next_version("1.0.5-rc.1", ["feat!: a"])), "2.0.0")

    def test_prerelease_pending_core_with_tag_increments(self) -> None:
        self.assertEqual(
            str(next_version("2.0.0-rc.1", ["fix: a"], prerelease="rc")),
            "2.0.0-rc.2",
        )

    def test_prerelease_pending_core_new_tag(self) -> None:
        self.assertEqual(
            str(next_version("2.0.0-alpha.3", ["fix: a"], prerelease="rc")),
            "2.0.0-rc.0",
        )

    def test_prerelease_major_on_x0_0_keeps_pending_core_with_tag(self) -> None:
        self.assertEqual(
            str(next_version("1.0.0-rc.1", ["feat!: a"], prerelease="rc")),
            "1.0.0-rc.2",
        )

    def test_prerelease_bumped_core_with_tag_starts_at_zero(self) -> None:
        self.assertEqual(
            str(next_version("1.3.2-rc.1", ["feat!: a"], prerelease="rc")),
            "2.0.0-rc.0",
        )

    def test_prerelease_tag_without_counter_starts_at_zero(self) -> None:
        self.assertEqual(
            str(next_version("1.0.0-rc", ["fix: a"], prerelease="rc")),
            "1.0.0-rc.0",
        )

    def test_rejects_wrong_commits_container(self) -> None:
        for bad in ("fix: a", None, {"fix: a"}, iter(["fix: a"])):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(TypeError):
                next_version("1.0.0", bad)  # type: ignore[arg-type]

    def test_rejects_non_str_commit_item(self) -> None:
        for bad in (None, ["fix: a"], 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_version("1.0.0", ["fix: a", bad])  # type: ignore[list-item]

    def test_malformed_commit_rejected_even_when_not_releasing(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "not conventional"])

    def test_rejects_bad_current_version(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_rejects_bad_prerelease_tag(self) -> None:
        for bad in ("", "rc!", "1", 3, b"rc"):
            with self.subTest(bad=bad), self.assertRaises((SemverBumpError, TypeError)):
                next_version("1.0.0", ["fix: a"], prerelease=bad)  # type: ignore[arg-type]

    def test_rejects_empty_prerelease_string_not_none(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], prerelease="")

    def test_none_prerelease_means_release(self) -> None:
        self.assertEqual(str(next_version("1.0.0", ["fix: a"], prerelease=None)), "1.0.1")


if __name__ == "__main__":
    unittest.main()
