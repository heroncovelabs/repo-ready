import unittest

from repo_ready.d30b_semver_bump_014 import (
    BumpLevel,
    ParsedTitle,
    SemVer,
    level_for_title,
    parse_commit_title,
    parse_version,
    semver_bump,
)


class TestParseVersion(unittest.TestCase):
    def test_plain_core(self) -> None:
        self.assertEqual(parse_version("1.2.3"), SemVer(1, 2, 3))

    def test_leading_v_is_dropped(self) -> None:
        self.assertEqual(parse_version("v0.4.0"), SemVer(0, 4, 0))

    def test_prerelease_and_build(self) -> None:
        v = parse_version("1.0.0-rc.1+build.5")
        self.assertEqual(v.prerelease, ("rc", "1"))
        self.assertEqual(v.build, ("build", "5"))
        self.assertEqual(str(v), "1.0.0-rc.1+build.5")

    def test_zero_is_allowed_and_large_ints(self) -> None:
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.0").major, big)

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("01.2.3")

    def test_rejects_leading_zero_numeric_prerelease(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2.3-01")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2.3\n")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("")

    def test_rejects_empty_prerelease_identifier(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2.3-rc..1")

    def test_rejects_non_str(self) -> None:
        for bad in (None, 123, b"1.2.3", ["1.2.3"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_version(bad)


class TestSemVerValidation(unittest.TestCase):
    def test_rejects_bool_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)

    def test_rejects_float_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 2.0, 0)

    def test_rejects_negative_component(self) -> None:
        with self.assertRaises(ValueError):
            SemVer(1, -1, 0)

    def test_rejects_list_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]

    def test_rejects_invalid_prerelease_identifier(self) -> None:
        with self.assertRaises(ValueError):
            SemVer(1, 0, 0, prerelease=("bad id",))

    def test_rejects_non_str_build_item(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, build=(7,))  # type: ignore[arg-type]

    def test_precedence_order(self) -> None:
        ordered = [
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
        keys = [parse_version(v).precedence_key() for v in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))


class TestParseCommitTitle(unittest.TestCase):
    def test_simple(self) -> None:
        self.assertEqual(
            parse_commit_title("fix: handle empty input"),
            ParsedTitle("fix", None, False, "handle empty input"),
        )

    def test_scope(self) -> None:
        parsed = parse_commit_title("feat(api/v2): add route")
        self.assertEqual(parsed.scope, "api/v2")
        self.assertEqual(parsed.type, "feat")

    def test_bang_marks_breaking(self) -> None:
        self.assertTrue(parse_commit_title("refactor(core)!: drop shim").breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: x").type, "feat")

    def test_rejects_missing_space_after_colon(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit_title("fix:no space")

    def test_rejects_empty_description(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit_title("fix: ")

    def test_rejects_blank_scope(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit_title("fix(): x")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit_title("fix: x\n")

    def test_rejects_plain_sentence(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit_title("Update readme")

    def test_rejects_non_str(self) -> None:
        for bad in (None, 1, ("fix: x",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit_title(bad)


class TestLevelForTitle(unittest.TestCase):
    def test_levels(self) -> None:
        cases = {
            "feat: a": BumpLevel.MINOR,
            "fix: a": BumpLevel.PATCH,
            "perf: a": BumpLevel.PATCH,
            "docs: a": BumpLevel.NONE,
            "chore: a": BumpLevel.NONE,
            "feat!: a": BumpLevel.MAJOR,
            "docs!: a": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(level_for_title(parse_commit_title(title)), level)

    def test_rejects_non_parsed(self) -> None:
        with self.assertRaises(TypeError):
            level_for_title("fix: a")  # type: ignore[arg-type]


class TestSemverBumpReleases(unittest.TestCase):
    def test_patch(self) -> None:
        r = semver_bump("1.2.3", ["fix: a"])
        self.assertEqual(r.next_version, SemVer(1, 2, 4))
        self.assertIs(r.level, BumpLevel.PATCH)

    def test_minor_resets_patch(self) -> None:
        self.assertEqual(semver_bump("1.2.3", ["feat: a", "fix: b"]).next_version, SemVer(1, 3, 0))

    def test_major_resets_minor_and_patch(self) -> None:
        r = semver_bump("1.2.3", ["feat: a", "fix!: b"])
        self.assertEqual(r.next_version, SemVer(2, 0, 0))
        self.assertIs(r.level, BumpLevel.MAJOR)

    def test_breaking_from_zero_is_major(self) -> None:
        self.assertEqual(semver_bump("0.9.1", ["feat!: x"]).next_version, SemVer(1, 0, 0))

    def test_no_releasable_commits_returns_none(self) -> None:
        r = semver_bump("1.2.3", ["docs: a", "chore(ci): b"])
        self.assertIsNone(r.next_version)
        self.assertIs(r.level, BumpLevel.NONE)

    def test_empty_titles_returns_none(self) -> None:
        r = semver_bump("1.2.3", [])
        self.assertIsNone(r.next_version)
        self.assertEqual(r.commits, ())

    def test_tuple_titles_accepted(self) -> None:
        self.assertEqual(semver_bump("1.0.0", ("fix: a",)).next_version, SemVer(1, 0, 1))

    def test_accepts_semver_object(self) -> None:
        self.assertEqual(semver_bump(SemVer(0, 1, 0), ["feat: a"]).next_version, SemVer(0, 2, 0))

    def test_build_metadata_not_carried(self) -> None:
        self.assertEqual(str(semver_bump("1.0.0+abc", ["fix: a"]).next_version), "1.0.1")

    def test_result_is_order_independent(self) -> None:
        a = semver_bump("1.0.0", ["fix: a", "feat: b", "docs: c"])
        b = semver_bump("1.0.0", ["docs: c", "feat: b", "fix: a"])
        self.assertEqual(a, b)

    def test_commits_sorted_by_level_then_type(self) -> None:
        r = semver_bump("1.0.0", ["fix: z", "docs: y", "feat(a): x", "fix!: w"])
        self.assertEqual([c.description for c in r.commits], ["w", "x", "z", "y"])

    def test_boundary_large_version(self) -> None:
        big = 10**20
        self.assertEqual(
            semver_bump(f"{big}.9.9", ["feat!: x"]).next_version, SemVer(big + 1, 0, 0)
        )


class TestSemverBumpPrerelease(unittest.TestCase):
    def test_first_prerelease(self) -> None:
        r = semver_bump("1.2.3", ["feat: a"], prerelease="rc")
        self.assertEqual(str(r.next_version), "1.3.0-rc.1")

    def test_counter_increments_on_same_line(self) -> None:
        r = semver_bump("1.3.0-rc.1", [], prerelease="rc")
        self.assertEqual(str(r.next_version), "1.3.0-rc.2")

    def test_counter_increments_with_commit_on_same_core(self) -> None:
        r = semver_bump("1.3.0-rc.2", ["fix: a"], prerelease="rc")
        self.assertEqual(str(r.next_version), "1.3.1-rc.1")

    def test_new_bump_restarts_counter(self) -> None:
        r = semver_bump("1.3.0-rc.4", ["feat!: a"], prerelease="rc")
        self.assertEqual(str(r.next_version), "2.0.0-rc.1")

    def test_different_identifier_restarts(self) -> None:
        r = semver_bump("1.3.0-rc.4", [], prerelease="beta")
        self.assertIsNone(r.next_version)
        r2 = semver_bump("1.3.0-rc.4", ["feat: a"], prerelease="beta")
        self.assertEqual(str(r2.next_version), "1.4.0-beta.1")

    def test_multipart_identifier(self) -> None:
        r = semver_bump("1.0.0-beta.x.2", [], prerelease="beta.x")
        self.assertEqual(str(r.next_version), "1.0.0-beta.x.3")

    def test_no_commits_on_release_is_none(self) -> None:
        self.assertIsNone(semver_bump("1.0.0", [], prerelease="rc").next_version)

    def test_graduation_to_release(self) -> None:
        self.assertEqual(str(semver_bump("1.3.0-rc.2", []).next_version), "1.3.0")

    def test_prerelease_with_numeric_last_part_rejected(self) -> None:
        with self.assertRaises(ValueError):
            semver_bump("1.0.0", ["fix: a"], prerelease="rc.1")

    def test_prerelease_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            semver_bump("1.0.0", ["fix: a"], prerelease="")

    def test_prerelease_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            semver_bump("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]


class TestSemverBumpInvalidInput(unittest.TestCase):
    def test_current_wrong_type(self) -> None:
        for bad in (None, 1, ("1", 0, 0)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                semver_bump(bad, [])  # type: ignore[arg-type]

    def test_current_malformed_string(self) -> None:
        with self.assertRaises(ValueError):
            semver_bump("1.0", [])

    def test_titles_not_a_sequence(self) -> None:
        for bad in (None, "fix: a", b"fix: a", {"fix: a"}, 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                semver_bump("1.0.0", bad)  # type: ignore[arg-type]

    def test_title_item_wrong_type(self) -> None:
        for bad in (None, ["fix: a"], 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                semver_bump("1.0.0", ["fix: a", bad])  # type: ignore[list-item]

    def test_malformed_title_reports_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"titles\[1\]"):
            semver_bump("1.0.0", ["fix: a", "not conventional"])

    def test_empty_title_rejected(self) -> None:
        with self.assertRaises(ValueError):
            semver_bump("1.0.0", [""])

    def test_title_with_line_break_rejected(self) -> None:
        with self.assertRaises(ValueError):
            semver_bump("1.0.0", ["fix: a\nfeat: b"])


if __name__ == "__main__":
    unittest.main()
