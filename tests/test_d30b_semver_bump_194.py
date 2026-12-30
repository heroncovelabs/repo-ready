import dataclasses
import itertools
import unittest

from repo_ready.d30b_semver_bump_194 import (
    Bump,
    CommitTitle,
    SemVer,
    SemverBumpError,
    determine_bump,
    next_version,
    parse_commit_title,
    parse_version,
)


def nv(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(next_version(current, titles, prerelease))


class TestParseVersion(unittest.TestCase):
    def test_core_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), SemVer(1, 2, 3))

    def test_zero_and_large_numbers(self) -> None:
        self.assertEqual(parse_version("0.0.0"), SemVer(0, 0, 0))
        big = 2**64
        self.assertEqual(parse_version(f"{big}.0.{big}"), SemVer(big, 0, big))

    def test_prerelease_and_build(self) -> None:
        version = parse_version("1.0.0-rc.1+build.5.sha-0a1")
        self.assertEqual(version.prerelease, ("rc", "1"))
        self.assertEqual(version.build, ("build", "5", "sha-0a1"))
        self.assertEqual(str(version), "1.0.0-rc.1+build.5.sha-0a1")

    def test_build_may_have_leading_zeros(self) -> None:
        self.assertEqual(parse_version("1.0.0+001").build, ("001",))

    def test_alphanumeric_prerelease_with_leading_zero(self) -> None:
        self.assertEqual(parse_version("1.0.0-0abc").prerelease, ("0abc",))

    def test_round_trip(self) -> None:
        for text in ("0.1.0", "10.20.30", "1.0.0-alpha", "1.0.0-x-y.0+z", "1.0.0+b"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_malformed_versions(self) -> None:
        bad = [
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "-1.2.3",
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "1.2.3-",
            "1.2.3+",
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3-rc.",
            "1.2.3+a..b",
            "1.2.3-rc_1",
            "1.2.3-é",
            "1.2.x",
            "1..3",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(SemverBumpError):
                    parse_version(text)

    def test_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", (1, 2, 3)):
            with self.subTest(value=value):
                with self.assertRaises(SemverBumpError):
                    parse_version(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SemverBumpError, ValueError))


class TestSemVer(unittest.TestCase):
    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            SemVer(1, 0, 0).major = 2  # type: ignore[misc]

    def test_invalid_fields(self) -> None:
        cases = [
            lambda: SemVer(-1, 0, 0),
            lambda: SemVer(1, True, 0),
            lambda: SemVer(1, 0, 1.0),  # type: ignore[arg-type]
            lambda: SemVer(1, 0, "0"),  # type: ignore[arg-type]
            lambda: SemVer(1, 0, 0, ("01",)),
            lambda: SemVer(1, 0, 0, ("",)),
            lambda: SemVer(1, 0, 0, ["rc"]),  # type: ignore[arg-type]
            lambda: SemVer(1, 0, 0, (), ("a b",)),
            lambda: SemVer(1, 0, 0, (), ("",)),
        ]
        for index, make in enumerate(cases):
            with self.subTest(index=index):
                with self.assertRaises(SemverBumpError):
                    make()

    def test_precedence_matches_spec_example(self) -> None:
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
        versions = [parse_version(text) for text in ordered]
        for low, high in zip(versions, versions[1:]):
            with self.subTest(low=str(low), high=str(high)):
                self.assertLess(low, high)
                self.assertFalse(high < low)
        shuffled = list(reversed(versions))
        self.assertEqual([str(v) for v in sorted(shuffled)], ordered)

    def test_build_ignored_for_precedence(self) -> None:
        a, b = parse_version("1.0.0+a"), parse_version("1.0.0+b")
        self.assertFalse(a < b)
        self.assertFalse(b < a)


class TestParseCommitTitle(unittest.TestCase):
    def test_simple(self) -> None:
        self.assertEqual(
            parse_commit_title("fix: handle empty input"),
            CommitTitle("fix", None, False, "handle empty input"),
        )

    def test_scope_and_breaking(self) -> None:
        title = parse_commit_title("feat(api/v2)!: drop legacy endpoints")
        self.assertEqual(title, CommitTitle("feat", "api/v2", True, "drop legacy endpoints"))
        self.assertIs(title.bump, Bump.MAJOR)

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: x").type, "feat")

    def test_bump_levels(self) -> None:
        cases = {
            "feat: a": Bump.MINOR,
            "fix: a": Bump.PATCH,
            "perf: a": Bump.PATCH,
            "docs: a": Bump.NONE,
            "chore(deps): a": Bump.NONE,
            "docs!: a": Bump.MAJOR,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertIs(parse_commit_title(text).bump, expected)

    def test_malformed_titles(self) -> None:
        bad = [
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:no space",
            "feat:  double space start",
            "feat: trailing space ",
            "feat: x\n",
            "feat: line\nbody",
            " feat: leading space",
            "feat (api): space before scope",
            "feat(): empty scope",
            "feat(api: unclosed",
            "feat(a)(b): two scopes",
            "feat!!: double bang",
            "feat!(api): bang before scope",
            "fe at: space in type",
            "feat2: digit in type",
            "BREAKING CHANGE: not a type",
            ": no type",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(SemverBumpError):
                    parse_commit_title(text)

    def test_non_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestDetermineBump(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertIs(determine_bump([]), Bump.NONE)

    def test_highest_wins(self) -> None:
        self.assertIs(determine_bump(["docs: a", "fix: b"]), Bump.PATCH)
        self.assertIs(determine_bump(["fix: a", "feat: b", "docs: c"]), Bump.MINOR)
        self.assertIs(determine_bump(["fix: a", "refactor!: b"]), Bump.MAJOR)

    def test_order_independent(self) -> None:
        titles = ["docs: a", "fix: b", "feat(x): c", "chore: d"]
        results = {determine_bump(list(p)) for p in itertools.permutations(titles)}
        self.assertEqual(results, {Bump.MINOR})

    def test_accepts_generator(self) -> None:
        self.assertIs(determine_bump(t for t in ["fix: a"]), Bump.PATCH)

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            determine_bump(["fix: a", "oops", "feat!: b"])
        self.assertIn("titles[1]", str(ctx.exception))

    def test_non_string_record(self) -> None:
        with self.assertRaises(SemverBumpError):
            determine_bump(["fix: a", 3])  # type: ignore[list-item]

    def test_string_is_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            determine_bump("fix: a")


class TestNextVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(nv("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(nv("1.2.3", ["feat: a"]), "1.3.0")
        self.assertEqual(nv("1.2.3", ["feat!: a"]), "2.0.0")

    def test_no_release_returns_current(self) -> None:
        self.assertEqual(nv("1.2.3+meta", []), "1.2.3+meta")
        self.assertEqual(nv("1.2.3", ["docs: a", "ci: b"]), "1.2.3")
        self.assertEqual(nv("1.0.0-rc.1", ["chore: a"], "rc"), "1.0.0-rc.1")

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(nv("1.2.3+sha.abc", ["fix: a"]), "1.2.4")

    def test_initial_development_breaking_bumps_minor(self) -> None:
        self.assertEqual(nv("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(nv("0.0.1", ["fix!: a"]), "0.1.0")
        self.assertEqual(nv("0.4.2", ["fix: a"]), "0.4.3")

    def test_accepts_semver_instance(self) -> None:
        self.assertEqual(next_version(SemVer(1, 0, 0), ["fix: a"]), SemVer(1, 0, 1))

    def test_large_numbers(self) -> None:
        big = 2**63 - 1
        self.assertEqual(nv(f"1.{big}.0", ["feat: a"]), f"1.{big + 1}.0")

    def test_prerelease_released(self) -> None:
        self.assertEqual(nv("2.0.0-rc.3", ["fix: a"]), "2.0.0")
        self.assertEqual(nv("2.0.0-rc.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(nv("1.3.0-beta", ["feat: a"]), "1.3.0")
        self.assertEqual(nv("1.2.4-rc.1", ["fix: a"]), "1.2.4")

    def test_prerelease_needs_bigger_bump(self) -> None:
        self.assertEqual(nv("1.2.4-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(nv("1.3.0-rc.1", ["feat!: a"]), "2.0.0")

    def test_start_prerelease(self) -> None:
        self.assertEqual(nv("1.2.3", ["feat: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(nv("1.2.3", ["fix!: a"], "alpha"), "2.0.0-alpha.1")

    def test_increment_prerelease_counter(self) -> None:
        self.assertEqual(nv("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(nv("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")
        self.assertEqual(nv("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_switch_prerelease_label(self) -> None:
        self.assertEqual(nv("1.3.0-alpha.4", ["fix: a"], "beta"), "1.3.0-beta.1")

    def test_prerelease_with_bigger_bump_restarts(self) -> None:
        self.assertEqual(nv("1.3.0-rc.2", ["feat!: a"], "rc"), "2.0.0-rc.1")

    def test_prerelease_must_increase(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-beta.2", ["fix: a"], "alpha")
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.x", ["fix: a"], "rc")

    def test_deterministic(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        first = next_version("1.0.0", titles, "rc")
        self.assertEqual(first, next_version("1.0.0", list(reversed(titles)), "rc"))
        self.assertEqual(str(first), "1.1.0-rc.1")

    def test_invalid_prerelease_label(self) -> None:
        for label in ("", "1", "01", "rc.1", "rc ", "rc\n", "r_c", 5):
            with self.subTest(label=label):
                with self.assertRaises(SemverBumpError):
                    next_version("1.0.0", ["fix: a"], label)  # type: ignore[arg-type]

    def test_invalid_current(self) -> None:
        for current in ("1.0", "v1.0.0", "1.0.0\n", None):
            with self.subTest(current=current):
                with self.assertRaises(SemverBumpError):
                    next_version(current, ["fix: a"])  # type: ignore[arg-type]

    def test_invalid_titles(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "not conventional"])


if __name__ == "__main__":
    unittest.main()
