import dataclasses
import unittest

from repo_ready.d30b_semver_bump_034 import (
    BumpLevel,
    CommitParseError,
    ConventionalCommit,
    ReleasePlan,
    SemVer,
    VersionParseError,
    bump_version,
    next_version,
    parse_commit,
    parse_version,
    plan_release,
)


class TestParseVersion(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), SemVer(1, 2, 3))

    def test_zero_version(self) -> None:
        self.assertEqual(parse_version("0.0.0").core, (0, 0, 0))

    def test_prerelease_and_build(self) -> None:
        v = parse_version("1.0.0-alpha.1+build.5")
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(v.build, ("build", "5"))

    def test_round_trip_str(self) -> None:
        self.assertEqual(str(parse_version("2.0.1-rc.2+sha.9")), "2.0.1-rc.2+sha.9")

    def test_large_components_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.0").major, big)

    def test_rejects_leading_zero(self) -> None:
        for text in ("01.0.0", "1.02.0", "1.0.03"):
            with self.subTest(text=text), self.assertRaises(VersionParseError):
                parse_version(text)

    def test_rejects_leading_zero_prerelease(self) -> None:
        with self.assertRaises(VersionParseError):
            parse_version("1.0.0-01")

    def test_rejects_missing_or_extra_components(self) -> None:
        for text in ("1.2", "1", "1.2.3.4", "", "v1.2.3", "1.2.3."):
            with self.subTest(text=text), self.assertRaises(VersionParseError):
                parse_version(text)

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(VersionParseError):
            parse_version("1.2.3\n")

    def test_rejects_whitespace_and_unicode_digits(self) -> None:
        for text in (" 1.2.3", "1.2.3 ", "\u0661.2.3"):
            with self.subTest(text=repr(text)), self.assertRaises(VersionParseError):
                parse_version(text)

    def test_rejects_empty_prerelease_identifier(self) -> None:
        with self.assertRaises(VersionParseError):
            parse_version("1.0.0-alpha..1")

    def test_non_string_is_type_error(self) -> None:
        for value in (None, 1, b"1.0.0", ["1.0.0"], True):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)  # type: ignore[arg-type]


class TestSemVerValidation(unittest.TestCase):
    def test_frozen(self) -> None:
        v = SemVer(1, 0, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            v.major = 2  # type: ignore[misc]

    def test_bool_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)  # type: ignore[arg-type]

    def test_float_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1.0, 0, 0)  # type: ignore[arg-type]

    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SemVer(-1, 0, 0)

    def test_prerelease_must_be_tuple_of_str(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=(1,))  # type: ignore[arg-type]

    def test_invalid_identifier_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SemVer(1, 0, 0, prerelease=("bad id",))
        with self.assertRaises(ValueError):
            SemVer(1, 0, 0, build=("",))


class TestParseCommit(unittest.TestCase):
    def test_plain_feat(self) -> None:
        c = parse_commit("feat: add thing")
        self.assertEqual(c, ConventionalCommit("feat", "add thing", None, False))
        self.assertEqual(c.level, BumpLevel.MINOR)

    def test_scope(self) -> None:
        c = parse_commit("fix(parser/core): handle eof")
        self.assertEqual(c.scope, "parser/core")
        self.assertEqual(c.level, BumpLevel.PATCH)

    def test_perf_is_patch(self) -> None:
        self.assertEqual(parse_commit("perf: faster").level, BumpLevel.PATCH)

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("docs(api)!: drop v1")
        self.assertTrue(c.breaking)
        self.assertEqual(c.level, BumpLevel.MAJOR)

    def test_breaking_footer_marks_breaking(self) -> None:
        msg = "fix: change default\n\nBody text.\n\nBREAKING CHANGE: default is now off"
        self.assertTrue(parse_commit(msg).breaking)

    def test_breaking_footer_hyphen_form(self) -> None:
        self.assertTrue(parse_commit("fix: x\n\nBREAKING-CHANGE: y").breaking)

    def test_breaking_word_in_body_without_footer_prefix_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nthis is not BREAKING CHANGE: nope").breaking)

    def test_non_releasing_type(self) -> None:
        c = parse_commit("chore: tidy")
        self.assertIsNone(c.level)

    def test_uppercase_type_rejected(self) -> None:
        with self.assertRaises(CommitParseError):
            parse_commit("FEAT: add")

    def test_missing_space_rejected(self) -> None:
        with self.assertRaises(CommitParseError):
            parse_commit("feat:add")

    def test_empty_description_rejected(self) -> None:
        for msg in ("feat: ", "feat:  ", "feat:"):
            with self.subTest(msg=msg), self.assertRaises(CommitParseError):
                parse_commit(msg)

    def test_outer_whitespace_in_description_rejected(self) -> None:
        with self.assertRaises(CommitParseError):
            parse_commit("feat:  padded")
        with self.assertRaises(CommitParseError):
            parse_commit("feat: padded ")

    def test_empty_scope_rejected(self) -> None:
        with self.assertRaises(CommitParseError):
            parse_commit("feat(): x")

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(CommitParseError):
            parse_commit("")

    def test_title_trailing_newline_is_not_part_of_title(self) -> None:
        # The title is the first line only; a trailing newline is a body separator.
        self.assertEqual(parse_commit("feat: ok\n").description, "ok")

    def test_non_string_message_is_type_error(self) -> None:
        for value in (None, b"feat: x", 1, ["feat: x"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_commit(value)  # type: ignore[arg-type]

    def test_conventional_commit_validates_fields(self) -> None:
        with self.assertRaises(TypeError):
            ConventionalCommit(["feat"], "x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ConventionalCommit("Feat", "x")
        with self.assertRaises(TypeError):
            ConventionalCommit("feat", "x", breaking=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ConventionalCommit("feat", "x\ny")


class TestBumpVersion(unittest.TestCase):
    def test_major_resets_minor_and_patch(self) -> None:
        self.assertEqual(bump_version("1.2.3", BumpLevel.MAJOR), SemVer(2, 0, 0))

    def test_minor_resets_patch(self) -> None:
        self.assertEqual(bump_version("1.2.3", BumpLevel.MINOR), SemVer(1, 3, 0))

    def test_patch(self) -> None:
        self.assertEqual(bump_version("1.2.3", BumpLevel.PATCH), SemVer(1, 2, 4))

    def test_accepts_semver_instance(self) -> None:
        self.assertEqual(bump_version(SemVer(0, 1, 0), BumpLevel.PATCH), SemVer(0, 1, 1))

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(str(bump_version("1.0.0+abc", BumpLevel.PATCH)), "1.0.1")

    def test_zero_major_breaking_goes_to_one(self) -> None:
        self.assertEqual(bump_version("0.9.4", BumpLevel.MAJOR), SemVer(1, 0, 0))

    def test_huge_numbers(self) -> None:
        big = 10**40
        self.assertEqual(bump_version(f"0.{big}.0", BumpLevel.MINOR).minor, big + 1)

    def test_prerelease_from_release(self) -> None:
        self.assertEqual(str(bump_version("1.2.3", BumpLevel.MINOR, "rc")), "1.3.0-rc.1")

    def test_prerelease_counter_increments_on_same_core(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-rc.1", BumpLevel.MINOR, "rc")), "1.3.0-rc.2")

    def test_prerelease_patch_on_same_core_keeps_train(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-rc.4", BumpLevel.PATCH, "rc")), "1.3.0-rc.5")

    def test_prerelease_counter_resets_on_new_core(self) -> None:
        self.assertEqual(str(bump_version("1.2.3-rc.4", BumpLevel.MINOR, "rc")), "1.3.0-rc.1")
        self.assertEqual(str(bump_version("1.3.1-rc.4", BumpLevel.MINOR, "rc")), "1.4.0-rc.1")

    def test_prerelease_different_identifier_restarts(self) -> None:
        # Same core, different identifier: the new train starts at .1.
        self.assertEqual(str(bump_version("1.3.0-beta.2", BumpLevel.MINOR, "rc")), "1.3.0-rc.1")
        self.assertEqual(str(bump_version("1.3.1-beta.2", BumpLevel.MINOR, "rc")), "1.4.0-rc.1")

    def test_prerelease_counter_at_large_value(self) -> None:
        big = 10**25
        out = bump_version(f"1.0.0-rc.{big}", BumpLevel.PATCH, "rc")
        self.assertEqual(out.prerelease, ("rc", str(big + 1)))  # same core: advance
        out = bump_version(f"1.0.1-rc.{big}", BumpLevel.MINOR, "rc")
        self.assertEqual(out.prerelease, ("rc", "1"))  # new core: restart

    def test_graduation_patch_drops_prerelease(self) -> None:
        self.assertEqual(str(bump_version("1.2.3-rc.2", BumpLevel.PATCH)), "1.2.3")

    def test_graduation_minor_with_zero_patch(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-rc.1", BumpLevel.MINOR)), "1.3.0")

    def test_graduation_minor_with_nonzero_patch_moves_on(self) -> None:
        self.assertEqual(str(bump_version("1.3.1-rc.1", BumpLevel.MINOR)), "1.4.0")

    def test_graduation_major_with_zero_minor_patch(self) -> None:
        self.assertEqual(str(bump_version("2.0.0-rc.1", BumpLevel.MAJOR)), "2.0.0")

    def test_graduation_major_otherwise_moves_on(self) -> None:
        self.assertEqual(str(bump_version("2.0.1-rc.1", BumpLevel.MAJOR)), "3.0.0")

    def test_invalid_prerelease_tag(self) -> None:
        for tag in ("", "1", "rc.1", "bad tag", "rc\n"):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                bump_version("1.0.0", BumpLevel.PATCH, tag)

    def test_prerelease_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            bump_version("1.0.0", BumpLevel.PATCH, 5)  # type: ignore[arg-type]

    def test_level_must_be_bump_level(self) -> None:
        for value in (1, "patch", None, True):
            with self.subTest(value=value), self.assertRaises(TypeError):
                bump_version("1.0.0", value)  # type: ignore[arg-type]

    def test_current_wrong_type(self) -> None:
        for value in (None, 1, ["1.0.0"], (1, 0, 0)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                bump_version(value, BumpLevel.PATCH)  # type: ignore[arg-type]


class TestPlanRelease(unittest.TestCase):
    def test_breaking_dominates(self) -> None:
        plan = plan_release("1.2.3", ["feat: a", "fix!: b", "fix: c"])
        self.assertEqual(plan.level, BumpLevel.MAJOR)
        self.assertEqual(plan.next_version, SemVer(2, 0, 0))

    def test_feat_beats_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), SemVer(1, 3, 0))

    def test_only_fixes(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "perf: b"]), SemVer(1, 2, 4))

    def test_non_releasing_commits_yield_none(self) -> None:
        plan = plan_release("1.2.3", ["docs: a", "chore: b", "ci: c"])
        self.assertIsNone(plan.level)
        self.assertIsNone(plan.next_version)
        self.assertIsNone(next_version("1.2.3", ["docs: a"]))

    def test_empty_commits_yield_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", []))
        self.assertIsNone(next_version("1.2.3", ()))

    def test_empty_commits_with_prerelease_yield_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", [], prerelease="rc"))

    def test_order_independent(self) -> None:
        a = ["feat: a", "fix(x): b", "docs: c", "fix!: d"]
        self.assertEqual(plan_release("0.1.0", a), plan_release("0.1.0", list(reversed(a))))

    def test_commits_sorted_deterministically(self) -> None:
        plan = plan_release("1.0.0", ["fix: b", "feat(z): a", "fix(a): a", "feat: a"])
        keys = [(c.type, c.scope or "", c.description) for c in plan.commits]
        self.assertEqual(keys, sorted(keys))

    def test_duplicate_commits_are_kept(self) -> None:
        plan = plan_release("1.0.0", ["fix: a", "fix: a"])
        self.assertEqual(len(plan.commits), 2)

    def test_accepts_mixed_inputs(self) -> None:
        commit = ConventionalCommit("feat", "built")
        self.assertEqual(next_version("1.0.0", [commit, "fix: x"]), SemVer(1, 1, 0))

    def test_prerelease_through_plan(self) -> None:
        plan = plan_release(SemVer(1, 0, 0), ["feat: a"], prerelease="beta")
        self.assertIsInstance(plan, ReleasePlan)
        self.assertEqual(str(plan.next_version), "1.1.0-beta.1")
        self.assertEqual(plan.current, SemVer(1, 0, 0))

    def test_commits_must_be_iterable_not_string(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "feat: a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.0.0", b"feat: a")  # type: ignore[arg-type]

    def test_commits_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", None)  # type: ignore[arg-type]

    def test_commit_item_wrong_type(self) -> None:
        for item in (None, 1, ["feat: a"], b"feat: a"):
            with self.subTest(item=item), self.assertRaises(TypeError):
                next_version("1.0.0", [item])  # type: ignore[list-item]

    def test_malformed_commit_title_raises(self) -> None:
        with self.assertRaises(CommitParseError):
            next_version("1.0.0", ["fix: ok", "not a commit"])

    def test_current_invalid_version_raises(self) -> None:
        with self.assertRaises(VersionParseError):
            next_version("1.0", ["fix: a"])

    def test_current_wrong_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_invalid_prerelease_in_plan_raises(self) -> None:
        with self.assertRaises(ValueError):
            plan_release("1.0.0", ["fix: a"], prerelease="1")
        with self.assertRaises(TypeError):
            plan_release("1.0.0", ["fix: a"], prerelease=0)  # type: ignore[arg-type]

    def test_generator_input_consumed_once(self) -> None:
        gen = (line for line in ["fix: a", "feat: b"])
        self.assertEqual(next_version("1.0.0", gen), SemVer(1, 1, 0))


if __name__ == "__main__":
    unittest.main()
