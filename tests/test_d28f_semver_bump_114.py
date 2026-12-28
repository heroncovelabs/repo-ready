import dataclasses
import itertools
import unittest

from repo_ready.d28f_semver_bump_114 import (
    Bump,
    CommitTitle,
    SemverBumpError,
    Version,
    determine_bump,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)


class TestParseVersion(unittest.TestCase):
    def test_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertTrue(version.is_prerelease)
        self.assertEqual(version.release, Version(1, 2, 3))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")

    def test_round_trip(self) -> None:
        for text in ("0.0.0", "10.20.30", "1.0.0-alpha-1.0x", "1.0.0+001", "1.0.0-0.3.7"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_large_numbers(self) -> None:
        big = 2**64
        self.assertEqual(parse_version(f"{big}.0.0").major, big)

    def test_malformed(self) -> None:
        for text in (
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            " 1.2.3",
            "1.2.3\n",
            "01.2.3",
            "1.02.3",
            "1.2.3-",
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3+",
            "1.2.3-rc_1",
            "-1.2.3",
        ):
            with self.subTest(text=text):
                with self.assertRaises(SemverBumpError):
                    parse_version(text)

    def test_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(123)  # type: ignore[arg-type]


class TestVersion(unittest.TestCase):
    def test_validation(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("01",))
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, (), ("",))
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]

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
        keys = [parse_version(v).precedence_key() for v in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))

    def test_build_ignored_for_precedence(self) -> None:
        self.assertEqual(
            parse_version("1.0.0+a").precedence_key(),
            parse_version("1.0.0+b").precedence_key(),
        )
        self.assertNotEqual(parse_version("1.0.0+a"), parse_version("1.0.0+b"))


class TestParseCommitTitle(unittest.TestCase):
    def test_full_title(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            CommitTitle("feat", "api", True, "drop v1 endpoints"),
        )

    def test_minimal_title_and_type_case(self) -> None:
        commit = parse_commit_title("Fix: handle empty input")
        self.assertEqual(commit, CommitTitle("fix", None, False, "handle empty input"))

    def test_bump_levels(self) -> None:
        cases = {
            "feat: a": Bump.MINOR,
            "fix: a": Bump.PATCH,
            "perf: a": Bump.PATCH,
            "docs: a": Bump.NONE,
            "chore(deps): a": Bump.NONE,
            "docs!: a": Bump.MAJOR,
        }
        for title, bump in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).bump, bump)

    def test_malformed(self) -> None:
        for title in (
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:no space",
            "feat :x",
            " feat: x",
            "feat: x\n",
            "feat(): x",
            "feat(a)(b): x",
            "1feat: x",
            "Merge branch 'main'",
        ):
            with self.subTest(title=title):
                with self.assertRaises(SemverBumpError):
                    parse_commit_title(title)

    def test_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestDetermineBump(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertIs(determine_bump([]), Bump.NONE)

    def test_strongest_wins_regardless_of_order(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c", "refactor!: d"]
        for perm in itertools.permutations(titles):
            self.assertIs(determine_bump(perm), Bump.MAJOR)

    def test_strict_rejects_malformed(self) -> None:
        with self.assertRaises(SemverBumpError):
            determine_bump(["feat: a", "oops"])

    def test_lenient_skips_malformed(self) -> None:
        self.assertIs(determine_bump(["oops", "fix: a"], strict=False), Bump.PATCH)

    def test_non_string_entries_always_raise(self) -> None:
        with self.assertRaises(TypeError):
            determine_bump(["fix: a", 7], strict=False)  # type: ignore[list-item]

    def test_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            determine_bump("feat: a")

    def test_accepts_generator(self) -> None:
        self.assertIs(determine_bump(t for t in ["feat: a"]), Bump.MINOR)


class TestNextVersion(unittest.TestCase):
    def check(self, current: str, titles: list[str], expected: str, **kwargs: object) -> None:
        self.assertEqual(str(next_version(current, titles, **kwargs)), expected)  # type: ignore[arg-type]

    def test_stable_bumps(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4")
        self.check("1.2.3", ["feat: a", "fix: b"], "1.3.0")
        self.check("1.2.3", ["feat!: a"], "2.0.0")
        self.check("0.0.0", ["fix: a"], "0.0.1")
        self.check("0.9.9", ["feat(x)!: a"], "1.0.0")

    def test_no_release_returns_current(self) -> None:
        current = parse_version("1.2.3-rc.1+meta")
        self.assertIs(next_version(current, []), current)
        self.assertIs(next_version(current, ["docs: a", "chore: b"]), current)
        self.assertIs(next_version(current, ["oops"], strict=False), current)

    def test_build_metadata_dropped(self) -> None:
        self.check("1.2.3+build.9", ["fix: a"], "1.2.4")

    def test_accepts_version_instance(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0), ["feat: a"]), Version(1, 1, 0))

    def test_prerelease_graduates(self) -> None:
        self.check("1.3.0-rc.2", ["fix: a"], "1.3.0")
        self.check("1.3.0-rc.2", ["feat: a"], "1.3.0")
        self.check("1.3.0-rc.2", ["feat!: a"], "2.0.0")
        self.check("1.2.4-rc.1", ["feat: a"], "1.3.0")
        self.check("2.0.0-rc.1", ["feat!: a"], "2.0.0")

    def test_start_prerelease(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4-rc.1", prerelease="rc")
        self.check("1.2.3", ["feat: a"], "1.3.0-beta.1", prerelease="beta")
        self.check("1.2.3", ["feat!: a"], "2.0.0-alpha.pre.1", prerelease="alpha.pre")

    def test_continue_prerelease_counter(self) -> None:
        self.check("1.3.0-rc.1", ["fix: a"], "1.3.0-rc.2", prerelease="rc")
        self.check("1.3.0-rc.9", ["feat: a"], "1.3.0-rc.10", prerelease="rc")

    def test_new_label_or_line_restarts_counter(self) -> None:
        self.check("1.3.0-alpha.4", ["fix: a"], "1.3.0-beta.1", prerelease="beta")
        self.check("1.3.0-rc.3", ["feat!: a"], "2.0.0-rc.1", prerelease="rc")
        self.check("1.3.0-rc", ["fix: a"], "1.3.0-rc.1", prerelease="rc")

    def test_backwards_label_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.2", ["fix: a"], prerelease="alpha")

    def test_invalid_label(self) -> None:
        for label in ("", "rc.", "rc_1", "rc.1", "01", "a..b"):
            with self.subTest(label=label):
                with self.assertRaises(SemverBumpError):
                    next_version("1.0.0", ["fix: a"], prerelease=label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]

    def test_invalid_label_checked_even_without_release(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", [], prerelease="")

    def test_invalid_current(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("v1.0.0", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version((1, 0, 0), ["fix: a"])  # type: ignore[arg-type]

    def test_strict_malformed_title(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["Merge pull request #1"])
        self.check("1.0.0", ["Merge pull request #1", "fix: a"], "1.0.1", strict=False)

    def test_deterministic_across_orderings(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        results = {next_version("1.0.0-rc.1", p, prerelease="rc") for p in itertools.permutations(titles)}
        self.assertEqual(results, {parse_version("1.0.0-rc.2")})


class TestSortVersions(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(sort_versions([]), ())

    def test_sorted_by_precedence_with_stable_ties(self) -> None:
        values = ["1.0.0+b", "1.0.0-rc.1", Version(0, 9, 0), "1.0.0+a", "1.0.0"]
        expected = ["0.9.0", "1.0.0-rc.1", "1.0.0", "1.0.0+a", "1.0.0+b"]
        for perm in itertools.permutations(values):
            self.assertEqual([str(v) for v in sort_versions(perm)], expected)

    def test_invalid_entries(self) -> None:
        with self.assertRaises(SemverBumpError):
            sort_versions(["1.0.0", "bad"])
        with self.assertRaises(TypeError):
            sort_versions([1])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
