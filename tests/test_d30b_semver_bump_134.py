import dataclasses
import unittest

from repo_ready.d30b_semver_bump_134 import (
    MAX_COMPONENT,
    Bump,
    ConventionalCommit,
    ReleasePlan,
    SemVer,
    SemVerBumpError,
    bump_for_messages,
    next_version,
    parse_commit_message,
    plan_release,
    sort_versions,
)


class ParseVersionTests(unittest.TestCase):
    def test_parses_core_version(self) -> None:
        v = SemVer.parse("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertEqual(v.prerelease, ())
        self.assertEqual(v.build, ())

    def test_parses_prerelease_and_build(self) -> None:
        v = SemVer.parse("1.0.0-alpha.1+build.5")
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(v.build, ("build", "5"))
        self.assertEqual(str(v), "1.0.0-alpha.1+build.5")

    def test_zero_components_are_valid(self) -> None:
        self.assertEqual(SemVer.parse("0.0.0").core, (0, 0, 0))

    def test_max_component_is_accepted(self) -> None:
        v = SemVer.parse(f"{MAX_COMPONENT}.0.0")
        self.assertEqual(v.major, MAX_COMPONENT)

    def test_component_above_max_is_rejected(self) -> None:
        with self.assertRaises(SemVerBumpError):
            SemVer.parse(f"{MAX_COMPONENT + 1}.0.0")

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(SemVerBumpError):
            SemVer.parse("01.2.3")

    def test_rejects_leading_zero_prerelease_number(self) -> None:
        with self.assertRaises(SemVerBumpError):
            SemVer.parse("1.0.0-rc.01")

    def test_rejects_v_prefix(self) -> None:
        with self.assertRaises(SemVerBumpError):
            SemVer.parse("v1.2.3")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(SemVerBumpError):
            SemVer.parse("1.2.3\n")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(SemVerBumpError):
            SemVer.parse("1.2")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(SemVerBumpError):
            SemVer.parse("")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            SemVer.parse(b"1.2.3")

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            SemVer.parse(None)

    def test_rejects_empty_prerelease_identifier(self) -> None:
        with self.assertRaises(SemVerBumpError):
            SemVer.parse("1.0.0-alpha..1")


class SemVerConstructionTests(unittest.TestCase):
    def test_direct_construction_validates_types(self) -> None:
        with self.assertRaises(TypeError):
            SemVer("1", 0, 0)  # type: ignore[arg-type]

    def test_bool_is_not_an_int_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)  # type: ignore[arg-type]

    def test_direct_construction_rejects_negative(self) -> None:
        with self.assertRaises(SemVerBumpError):
            SemVer(-1, 0, 0)

    def test_direct_construction_rejects_bad_prerelease_type(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]

    def test_direct_construction_rejects_non_str_identifier(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=(1,))  # type: ignore[arg-type]

    def test_direct_construction_rejects_invalid_identifier(self) -> None:
        with self.assertRaises(SemVerBumpError):
            SemVer(1, 0, 0, prerelease=("rc 1",))

    def test_direct_construction_rejects_bad_build_identifier(self) -> None:
        with self.assertRaises(SemVerBumpError):
            SemVer(1, 0, 0, build=("",))

    def test_is_frozen(self) -> None:
        v = SemVer(1, 0, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            v.major = 2  # type: ignore[misc]


class PrecedenceTests(unittest.TestCase):
    def test_sorts_by_semver_precedence(self) -> None:
        # Example ordering from the SemVer 2.0.0 specification.
        texts = [
            "1.0.0",
            "2.0.0",
            "1.0.0-rc.1",
            "1.0.0-beta.11",
            "1.0.0-beta.2",
            "1.0.0-beta",
            "1.0.0-alpha.beta",
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.3.7",
        ]
        ordered = sort_versions([SemVer.parse(t) for t in texts])
        self.assertEqual(
            [str(v) for v in ordered],
            [
                "1.0.0-alpha",
                "1.0.0-alpha.1",
                "1.0.0-alpha.beta",
                "1.0.0-beta",
                "1.0.0-beta.2",
                "1.0.0-beta.11",
                "1.0.0-rc.1",
                "1.0.0",
                "1.3.7",
                "2.0.0",
            ],
        )

    def test_sort_is_deterministic_regardless_of_input_order(self) -> None:
        a = SemVer.parse("1.0.0-rc.1")
        b = SemVer.parse("1.0.0")
        self.assertEqual(sort_versions([a, b]), sort_versions([b, a]))

    def test_build_metadata_ignored_for_precedence(self) -> None:
        a = SemVer.parse("1.0.0+zzz")
        b = SemVer.parse("1.0.0+aaa")
        self.assertEqual(a.precedence_key(), b.precedence_key())

    def test_sort_empty_sequence(self) -> None:
        self.assertEqual(sort_versions([]), ())

    def test_sort_returns_tuple(self) -> None:
        self.assertIsInstance(sort_versions((SemVer(1, 0, 0),)), tuple)

    def test_sort_rejects_non_sequence(self) -> None:
        with self.assertRaises(TypeError):
            sort_versions("1.0.0")

    def test_sort_rejects_string_elements(self) -> None:
        with self.assertRaises(TypeError):
            sort_versions(["1.0.0"])

    def test_sort_rejects_none_element(self) -> None:
        with self.assertRaises(TypeError):
            sort_versions([SemVer(1, 0, 0), None])


class ParseCommitTests(unittest.TestCase):
    def test_feature_title(self) -> None:
        c = parse_commit_message("feat: add export")
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.description, "add export")
        self.assertFalse(c.breaking)
        self.assertEqual(c.bump, Bump.MINOR)

    def test_scope_and_uppercase_type(self) -> None:
        c = parse_commit_message("FIX(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.bump, Bump.PATCH)

    def test_perf_is_patch(self) -> None:
        self.assertEqual(parse_commit_message("perf: faster").bump, Bump.PATCH)

    def test_other_type_is_no_release(self) -> None:
        self.assertEqual(parse_commit_message("docs: readme").bump, Bump.NONE)

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit_message("refactor(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.bump, Bump.MAJOR)

    def test_breaking_change_footer(self) -> None:
        c = parse_commit_message("fix: x\n\nBREAKING CHANGE: config moved")
        self.assertTrue(c.breaking)
        self.assertEqual(c.bump, Bump.MAJOR)

    def test_breaking_hyphen_footer(self) -> None:
        c = parse_commit_message("chore: y\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(c.breaking)

    def test_breaking_footer_in_title_is_not_footer(self) -> None:
        c = parse_commit_message("chore: BREAKING CHANGE: text")
        self.assertFalse(c.breaking)

    def test_breaking_footer_must_start_line(self) -> None:
        c = parse_commit_message("fix: x\n\nnote BREAKING CHANGE: text")
        self.assertFalse(c.breaking)

    def test_crlf_message_parses(self) -> None:
        c = parse_commit_message("feat: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(c.breaking)
        self.assertEqual(c.title, "feat: a")

    def test_trailing_newline_title(self) -> None:
        self.assertEqual(parse_commit_message("fix: a\n").title, "fix: a")

    def test_title_is_returned_stripped(self) -> None:
        self.assertEqual(parse_commit_message("  fix: a  \n").title, "fix: a")

    def test_returns_conventional_commit(self) -> None:
        self.assertIsInstance(parse_commit_message("fix: a"), ConventionalCommit)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_message(b"fix: a")

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_message(None)

    def test_rejects_empty_message(self) -> None:
        with self.assertRaises(SemVerBumpError):
            parse_commit_message("")

    def test_rejects_blank_title(self) -> None:
        with self.assertRaises(SemVerBumpError):
            parse_commit_message("\n\nfix: body only")

    def test_rejects_non_conventional_title(self) -> None:
        with self.assertRaises(SemVerBumpError):
            parse_commit_message("Merge branch 'main'")

    def test_rejects_empty_description(self) -> None:
        with self.assertRaises(SemVerBumpError):
            parse_commit_message("fix: ")

    def test_rejects_missing_space_after_colon(self) -> None:
        with self.assertRaises(SemVerBumpError):
            parse_commit_message("fix:x")

    def test_rejects_empty_scope(self) -> None:
        with self.assertRaises(SemVerBumpError):
            parse_commit_message("fix(): x")

    def test_rejects_control_character_in_title(self) -> None:
        with self.assertRaises(SemVerBumpError):
            parse_commit_message("fix: a\x07b")

    def test_rejects_tab_in_title(self) -> None:
        with self.assertRaises(SemVerBumpError):
            parse_commit_message("fix:\ta")


class BumpTests(unittest.TestCase):
    def test_bump_order(self) -> None:
        self.assertLess(Bump.NONE, Bump.PATCH)
        self.assertLess(Bump.PATCH, Bump.MINOR)
        self.assertLess(Bump.MINOR, Bump.MAJOR)

    def test_empty_messages_give_none(self) -> None:
        self.assertEqual(bump_for_messages([]), Bump.NONE)

    def test_strongest_bump_wins_in_any_order(self) -> None:
        msgs = ["fix: a", "feat: b", "docs: c"]
        self.assertEqual(bump_for_messages(msgs), Bump.MINOR)
        self.assertEqual(bump_for_messages(list(reversed(msgs))), Bump.MINOR)

    def test_breaking_beats_feature(self) -> None:
        self.assertEqual(
            bump_for_messages(["feat: a", "fix!: b"]), Bump.MAJOR
        )

    def test_tuple_input_accepted(self) -> None:
        self.assertEqual(bump_for_messages(("fix: a",)), Bump.PATCH)

    def test_rejects_string_instead_of_list(self) -> None:
        with self.assertRaises(TypeError):
            bump_for_messages("fix: a")

    def test_rejects_non_str_element(self) -> None:
        with self.assertRaises(TypeError):
            bump_for_messages(["fix: a", ["fix: b"]])

    def test_rejects_malformed_element(self) -> None:
        with self.assertRaises(SemVerBumpError):
            bump_for_messages(["fix: a", "random text"])

    def test_rejects_none_messages(self) -> None:
        with self.assertRaises(TypeError):
            bump_for_messages(None)

    def test_rejects_dict_messages(self) -> None:
        with self.assertRaises(TypeError):
            bump_for_messages({"fix: a": 1})


class NextVersionTests(unittest.TestCase):
    def test_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", Bump.PATCH)), "1.2.4")

    def test_minor_resets_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", Bump.MINOR)), "1.3.0")

    def test_major_resets_minor_and_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", Bump.MAJOR)), "2.0.0")

    def test_accepts_semver_instance(self) -> None:
        self.assertEqual(str(next_version(SemVer(0, 1, 0), Bump.MINOR)), "0.2.0")

    def test_from_zero(self) -> None:
        self.assertEqual(str(next_version("0.0.0", Bump.PATCH)), "0.0.1")

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(str(next_version("1.0.0+meta", Bump.PATCH)), "1.0.1")

    def test_none_bump_rejected(self) -> None:
        with self.assertRaises(SemVerBumpError):
            next_version("1.0.0", Bump.NONE)

    def test_non_bump_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", 1)

    def test_bool_bump_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", True)

    def test_none_current_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, Bump.PATCH)

    def test_tuple_current_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version((1, 0, 0), Bump.PATCH)

    def test_invalid_current_string_rejected(self) -> None:
        with self.assertRaises(SemVerBumpError):
            next_version("1.0", Bump.PATCH)

    def test_overflow_at_max_component_rejected(self) -> None:
        with self.assertRaises(SemVerBumpError):
            next_version(f"{MAX_COMPONENT}.0.0", Bump.MAJOR)

    def test_max_minus_one_increments_to_max(self) -> None:
        v = next_version(f"1.{MAX_COMPONENT - 1}.0", Bump.MINOR)
        self.assertEqual(v.minor, MAX_COMPONENT)

    def test_patch_overflow_rejected(self) -> None:
        with self.assertRaises(SemVerBumpError):
            next_version(f"1.0.{MAX_COMPONENT}", Bump.PATCH)


class PrereleaseTests(unittest.TestCase):
    def test_first_prerelease_on_channel(self) -> None:
        self.assertEqual(
            str(next_version("1.2.0", Bump.MINOR, channel="rc")), "1.3.0-rc.1"
        )

    def test_prerelease_increments_same_channel(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.1", Bump.MINOR, channel="rc")),
            "1.3.0-rc.2",
        )

    def test_prerelease_on_other_channel_restarts(self) -> None:
        self.assertEqual(
            str(next_version("1.3.0-rc.4", Bump.MINOR, channel="beta")),
            "1.3.0-beta.1",
        )

    def test_channel_candidate_covering_bump_keeps_core(self) -> None:
        self.assertEqual(
            str(next_version("1.2.0-rc.4", Bump.MINOR, channel="rc")),
            "1.2.0-rc.5",
        )

    def test_channel_change_with_new_core_restarts(self) -> None:
        self.assertEqual(
            str(next_version("1.2.1-rc.4", Bump.MINOR, channel="rc")),
            "1.3.0-rc.1",
        )

    def test_patch_on_prerelease_releases_core(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", Bump.PATCH)), "1.2.0")

    def test_minor_on_zero_patch_prerelease_releases_core(self) -> None:
        self.assertEqual(str(next_version("2.1.0-beta.3", Bump.MINOR)), "2.1.0")

    def test_minor_on_nonzero_patch_prerelease_bumps_minor(self) -> None:
        self.assertEqual(str(next_version("2.1.1-beta.3", Bump.MINOR)), "2.2.0")

    def test_major_on_zero_zero_prerelease_releases_core(self) -> None:
        self.assertEqual(str(next_version("2.0.0-rc.1", Bump.MAJOR)), "2.0.0")

    def test_major_on_nonzero_minor_prerelease_bumps_major(self) -> None:
        self.assertEqual(str(next_version("2.1.0-rc.1", Bump.MAJOR)), "3.0.0")

    def test_release_without_channel_drops_prerelease(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", Bump.PATCH)), "1.2.0")

    def test_channel_with_non_numeric_suffix_restarts(self) -> None:
        self.assertEqual(
            str(next_version("1.0.0-rc.x", Bump.PATCH, channel="rc")),
            "1.0.0-rc.1",
        )

    def test_channel_with_extra_identifiers_restarts(self) -> None:
        self.assertEqual(
            str(next_version("1.0.0-rc.1.2", Bump.PATCH, channel="rc")),
            "1.0.0-rc.1",
        )

    def test_channel_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", Bump.PATCH, channel=1)  # type: ignore[arg-type]

    def test_channel_rejects_empty(self) -> None:
        with self.assertRaises(SemVerBumpError):
            next_version("1.0.0", Bump.PATCH, channel="")

    def test_channel_rejects_purely_numeric(self) -> None:
        with self.assertRaises(SemVerBumpError):
            next_version("1.0.0", Bump.PATCH, channel="1")

    def test_channel_rejects_leading_zero_number(self) -> None:
        with self.assertRaises(SemVerBumpError):
            next_version("1.0.0", Bump.PATCH, channel="01")

    def test_channel_rejects_space(self) -> None:
        with self.assertRaises(SemVerBumpError):
            next_version("1.0.0", Bump.PATCH, channel="r c")

    def test_channel_rejects_trailing_newline(self) -> None:
        with self.assertRaises(SemVerBumpError):
            next_version("1.0.0", Bump.PATCH, channel="rc\n")

    def test_prerelease_number_overflow_rejected(self) -> None:
        with self.assertRaises(SemVerBumpError):
            next_version(
                SemVer(1, 0, 0, prerelease=("rc", str(MAX_COMPONENT))),
                Bump.PATCH,
                channel="rc",
            )


class PlanReleaseTests(unittest.TestCase):
    def test_plan_for_feature_and_fix(self) -> None:
        plan = plan_release("1.4.2", ["fix: a", "feat: b"])
        self.assertIsInstance(plan, ReleasePlan)
        self.assertEqual(plan.bump, Bump.MINOR)
        self.assertEqual(str(plan.next_version), "1.5.0")
        self.assertEqual(str(plan.current), "1.4.2")
        self.assertEqual(plan.breaking_titles, ())

    def test_breaking_titles_sorted(self) -> None:
        plan = plan_release(
            "1.0.0",
            ["feat!: zeta", "fix: x", "refactor!: alpha"],
        )
        self.assertEqual(plan.bump, Bump.MAJOR)
        self.assertEqual(str(plan.next_version), "2.0.0")
        self.assertEqual(plan.breaking_titles, ("feat!: zeta", "refactor!: alpha"))

    def test_breaking_titles_order_independent(self) -> None:
        a = plan_release("1.0.0", ["feat!: b", "fix!: a"])
        b = plan_release("1.0.0", ["fix!: a", "feat!: b"])
        self.assertEqual(a.breaking_titles, b.breaking_titles)

    def test_no_releasable_commits_keeps_version(self) -> None:
        plan = plan_release("1.0.0-rc.1", ["docs: a", "chore: b"])
        self.assertEqual(plan.bump, Bump.NONE)
        self.assertEqual(str(plan.next_version), "1.0.0-rc.1")

    def test_empty_messages_keep_version(self) -> None:
        plan = plan_release("3.2.1", [])
        self.assertEqual(plan.bump, Bump.NONE)
        self.assertEqual(str(plan.next_version), "3.2.1")

    def test_plan_with_channel(self) -> None:
        plan = plan_release("1.0.0", ["feat: a"], channel="rc")
        self.assertEqual(str(plan.next_version), "1.1.0-rc.1")

    def test_plan_with_channel_and_no_release_keeps_version(self) -> None:
        plan = plan_release("1.0.0", ["docs: a"], channel="rc")
        self.assertEqual(str(plan.next_version), "1.0.0")

    def test_plan_is_frozen(self) -> None:
        plan = plan_release("1.0.0", [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.bump = Bump.MAJOR  # type: ignore[misc]

    def test_plan_rejects_bad_current(self) -> None:
        with self.assertRaises(TypeError):
            plan_release(1, ["fix: a"])

    def test_plan_rejects_bad_current_string(self) -> None:
        with self.assertRaises(SemVerBumpError):
            plan_release("1.0", ["fix: a"])

    def test_plan_rejects_non_list_messages(self) -> None:
        with self.assertRaises(TypeError):
            plan_release("1.0.0", None)

    def test_plan_rejects_string_messages(self) -> None:
        with self.assertRaises(TypeError):
            plan_release("1.0.0", "fix: a")

    def test_plan_rejects_bad_channel(self) -> None:
        with self.assertRaises(SemVerBumpError):
            plan_release("1.0.0", ["fix: a"], channel="2")

    def test_plan_rejects_malformed_message(self) -> None:
        with self.assertRaises(SemVerBumpError):
            plan_release("1.0.0", ["fix: a", "oops"])

    def test_plan_rejects_non_str_message(self) -> None:
        with self.assertRaises(TypeError):
            plan_release("1.0.0", [None])

    def test_plan_rejects_overflow(self) -> None:
        with self.assertRaises(SemVerBumpError):
            plan_release(f"{MAX_COMPONENT}.0.0", ["feat!: x"])

    def test_plan_no_release_at_max_does_not_overflow(self) -> None:
        plan = plan_release(f"{MAX_COMPONENT}.0.0", ["docs: x"])
        self.assertEqual(plan.next_version.major, MAX_COMPONENT)


if __name__ == "__main__":
    unittest.main()
