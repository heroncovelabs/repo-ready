import unittest

from repo_ready.d28f_semver_bump_184 import (
    BumpLevel,
    ConventionalCommit,
    SemverBumpError,
    Version,
    bump_level,
    compare_versions,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)


class TestParseVersion(unittest.TestCase):
    def test_full_version_round_trips(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")
        self.assertTrue(version.is_prerelease)

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = "999999999999999999999.0.0"
        self.assertEqual(str(parse_version(big)), big)
        self.assertEqual(parse_version("1.0.0-0-a.--").prerelease, ("0-a", "--"))
        self.assertEqual(parse_version("1.0.0+001").build, ("001",))

    def test_rejects_malformed_versions(self) -> None:
        for text in ("", "1", "1.2", "v1.2.3", " 1.2.3", "1.2.3 ", "01.2.3", "1.2.3-", "1.2.3-01",
                     "1.2.3-a..b", "1.2.3+", "1.2.3+a_b", "1.2.3-rc.1\n", "-1.2.3"):
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", ["1.2.3"]):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_version(value)

    def test_dataclass_validates_fields(self) -> None:
        bad = [
            (-1, 0, 0),
            (True, 0, 0),
            (1.0, 0, 0),
            (1, 0, 0, ["rc"]),
            (1, 0, 0, ("",)),
            (1, 0, 0, ("01",)),
            (1, 0, 0, (), ("a b",)),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(SemverBumpError):
                Version(*args)


class TestOrdering(unittest.TestCase):
    SPEC_ORDER = [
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

    def test_sort_follows_spec_precedence(self) -> None:
        shuffled = list(reversed(self.SPEC_ORDER))
        shuffled[2], shuffled[7] = shuffled[7], shuffled[2]
        self.assertEqual([str(v) for v in sort_versions(shuffled)], self.SPEC_ORDER)

    def test_compare_versions(self) -> None:
        for lower, higher in zip(self.SPEC_ORDER, self.SPEC_ORDER[1:]):
            with self.subTest(lower=lower, higher=higher):
                self.assertEqual(compare_versions(lower, higher), -1)
                self.assertEqual(compare_versions(higher, lower), 1)
        self.assertEqual(compare_versions("1.0.0+a", Version(1, 0, 0, (), ("b",))), 0)

    def test_sort_is_deterministic_with_build_metadata(self) -> None:
        versions = ["1.0.0+b", "1.0.0+a", "1.0.0", "0.9.0"]
        expected = ["0.9.0", "1.0.0", "1.0.0+a", "1.0.0+b"]
        self.assertEqual([str(v) for v in sort_versions(versions)], expected)
        self.assertEqual([str(v) for v in sort_versions(reversed(versions))], expected)

    def test_sort_edge_cases(self) -> None:
        self.assertEqual(sort_versions([]), [])
        for bad in ("1.0.0", None, ["1.0.0", "nope"]):
            with self.subTest(bad=bad), self.assertRaises(SemverBumpError):
                sort_versions(bad)


class TestParseCommitTitle(unittest.TestCase):
    def test_parses_all_parts(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            ConventionalCommit(type="feat", scope="api", breaking=True, description="drop v1 endpoints"),
        )
        self.assertEqual(
            parse_commit_title("  Fix: handle empty rows  "),
            ConventionalCommit(type="fix", scope=None, breaking=False, description="handle empty rows"),
        )

    def test_levels(self) -> None:
        cases = {
            "feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "perf(db): x": BumpLevel.PATCH,
            "docs: x": BumpLevel.NONE,
            "chore!: x": BumpLevel.MAJOR,
            "refactor(core)!: x": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).level, level)

    def test_rejects_malformed_titles(self) -> None:
        for title in ("", "feat", "feat:", "feat:x", "feat: ", "feat x: y", "feat(): x", "feat( a): x",
                      "feat(a)(b): x", "1feat: x", "Merge branch 'main'", "feat: x\nbody", "feat !: x"):
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"feat: x"):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_commit_title(value)


class TestBumpLevel(unittest.TestCase):
    def test_highest_level_wins_in_any_order(self) -> None:
        titles = ["docs: readme", "fix: a", "feat: b", "chore: c"]
        self.assertIs(bump_level(titles), BumpLevel.MINOR)
        self.assertIs(bump_level(reversed(titles)), BumpLevel.MINOR)
        self.assertIs(bump_level(titles + ["fix!: api"]), BumpLevel.MAJOR)

    def test_empty_input(self) -> None:
        self.assertIs(bump_level([]), BumpLevel.NONE)
        self.assertIs(bump_level(iter(())), BumpLevel.NONE)

    def test_strict_reports_index_of_malformed_title(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, r"titles\[1\]"):
            bump_level(["fix: a", "oops"])

    def test_lenient_skips_free_form_titles_but_not_non_strings(self) -> None:
        self.assertIs(bump_level(["Merge pull request #1", "fix: a"], strict=False), BumpLevel.PATCH)
        with self.assertRaises(SemverBumpError):
            bump_level(["fix: a", None], strict=False)

    def test_rejects_non_iterables(self) -> None:
        for value in ("feat: x", b"feat: x", None, 5):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                bump_level(value)


class TestNextVersion(unittest.TestCase):
    def check(self, current: str, titles: list[str], expected: str, **kwargs) -> None:
        self.assertEqual(str(next_version(current, titles, **kwargs)), expected)

    def test_release_bumps(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4")
        self.check("1.2.3", ["fix: a", "feat: b"], "1.3.0")
        self.check("1.2.3", ["feat: b", "fix(x)!: c"], "2.0.0")
        self.check("0.0.0", ["feat: first"], "0.1.0")

    def test_no_release_returns_current(self) -> None:
        self.check("1.2.3+meta", [], "1.2.3+meta")
        self.check("1.2.3-rc.1", ["docs: a", "chore: b"], "1.2.3-rc.1", prerelease="rc")

    def test_build_metadata_dropped(self) -> None:
        self.check("1.2.3+build.9", ["fix: a"], "1.2.4")

    def test_accepts_version_instance(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0), ["feat: a"]), Version(1, 1, 0))

    def test_prerelease_from_release(self) -> None:
        self.check("1.2.3", ["feat: a"], "1.3.0-rc.1", prerelease="rc")
        self.check("1.2.3", ["feat!: a"], "2.0.0-beta.1", prerelease="beta")

    def test_prerelease_counter_increments(self) -> None:
        self.check("1.3.0-rc.1", ["fix: a"], "1.3.0-rc.2", prerelease="rc")
        self.check("1.3.0-rc.9", ["feat: a"], "1.3.0-rc.10", prerelease="rc")
        self.check("2.0.0-rc.1", ["feat!: a"], "2.0.0-rc.2", prerelease="rc")

    def test_prerelease_label_change_restarts_counter(self) -> None:
        self.check("1.3.0-alpha.4", ["fix: a"], "1.3.0-beta.1", prerelease="beta")
        self.check("1.3.0-rc", ["fix: a"], "1.3.0-rc.1", prerelease="rc")

    def test_prerelease_escalates_when_target_too_small(self) -> None:
        self.check("1.2.4-rc.2", ["feat: a"], "1.3.0-rc.1", prerelease="rc")
        self.check("1.3.0-rc.2", ["fix!: a"], "2.0.0-rc.1", prerelease="rc")

    def test_prerelease_promoted_to_release(self) -> None:
        self.check("1.3.0-rc.2", ["fix: a"], "1.3.0")
        self.check("2.0.0-rc.1", ["feat!: a"], "2.0.0")
        self.check("1.2.4-rc.1", ["feat: a"], "1.3.0")

    def test_rejects_prerelease_going_backwards(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-beta.1", ["fix: a"], prerelease="alpha")

    def test_rejects_invalid_prerelease_label(self) -> None:
        for label in ("", "1", "rc.1", "r c", "rc_1", 3):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], prerelease=label)

    def test_rejects_invalid_inputs(self) -> None:
        cases = [
            ("v1.0.0", ["fix: a"]),
            (None, ["fix: a"]),
            ("1.0.0", "fix: a"),
            ("1.0.0", ["fix: a", "garbage"]),
            ("1.0.0", [42]),
        ]
        for current, titles in cases:
            with self.subTest(current=current, titles=titles), self.assertRaises(SemverBumpError):
                next_version(current, titles)

    def test_lenient_mode(self) -> None:
        self.check("1.0.0", ["Merge branch 'dev'", "feat: a"], "1.1.0", strict=False)
        self.check("1.0.0", ["Merge branch 'dev'"], "1.0.0", strict=False)

    def test_is_deterministic(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        self.assertEqual(next_version("1.0.0", titles), next_version("1.0.0", list(reversed(titles))))


if __name__ == "__main__":
    unittest.main()
