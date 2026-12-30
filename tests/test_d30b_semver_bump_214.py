import dataclasses
import unittest

from repo_ready.d30b_semver_bump_214 import (
    KNOWN_TYPES,
    BumpLevel,
    ConventionalCommit,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)


def bump(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(next_version(current, titles, prerelease))


class TestParseVersion(unittest.TestCase):
    def test_core_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_zero_and_large_components(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = 2**64
        self.assertEqual(parse_version(f"{big}.0.{big}"), Version(big, 0, big))

    def test_prerelease_and_build(self) -> None:
        version = parse_version("1.0.0-rc.1+build.5.x-y")
        self.assertEqual(version.prerelease, ("rc", "1"))
        self.assertEqual(version.build, ("build", "5", "x-y"))
        self.assertEqual(str(version), "1.0.0-rc.1+build.5.x-y")

    def test_round_trip(self) -> None:
        for text in ("0.1.0", "1.0.0-alpha", "1.0.0-0.3.7", "1.0.0-x.7.z.92", "1.0.0+001", "1.0.0--"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_rejects_malformed(self) -> None:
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
            "1.2.3+build..1",
            "1.2.3-r_c",
            "1.2.3+b@d",
            "1..3",
            "1.2.x",
            "١.2.3",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(SemverBumpError):
                    parse_version(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(123)  # type: ignore[arg-type]


class TestVersionValidation(unittest.TestCase):
    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]

    def test_rejects_bad_components(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, 1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, "0")  # type: ignore[arg-type]

    def test_rejects_bad_identifiers(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]
        for prerelease in (("",), ("01",), ("rc.1",), ("r c",), (1,)):
            with self.subTest(prerelease=prerelease):
                with self.assertRaises(SemverBumpError):
                    Version(1, 0, 0, prerelease)  # type: ignore[arg-type]
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, (), ("",))


class TestSortVersions(unittest.TestCase):
    def test_semver_spec_precedence(self) -> None:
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
            "10.0.0",
        ]
        shuffled = [parse_version(text) for text in reversed(ordered)]
        self.assertEqual([str(v) for v in sort_versions(shuffled)], ordered)

    def test_build_metadata_ties_are_deterministic(self) -> None:
        versions = [parse_version(t) for t in ("1.0.0+b", "1.0.0", "1.0.0+a")]
        expected = ["1.0.0", "1.0.0+a", "1.0.0+b"]
        self.assertEqual([str(v) for v in sort_versions(versions)], expected)
        self.assertEqual([str(v) for v in sort_versions(reversed(versions))], expected)

    def test_empty(self) -> None:
        self.assertEqual(sort_versions([]), [])

    def test_rejects_non_versions(self) -> None:
        with self.assertRaises(TypeError):
            sort_versions(["1.0.0"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            sort_versions("1.0.0")  # type: ignore[arg-type]


class TestParseCommitTitle(unittest.TestCase):
    def test_plain(self) -> None:
        self.assertEqual(
            parse_commit_title("fix: handle empty input"),
            ConventionalCommit("fix", None, False, "handle empty input"),
        )

    def test_scope_and_breaking(self) -> None:
        commit = parse_commit_title("feat(api/v2)!: drop legacy endpoint")
        self.assertEqual(commit, ConventionalCommit("feat", "api/v2", True, "drop legacy endpoint"))
        self.assertIs(commit.level, BumpLevel.MAJOR)

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: add x").type, "feat")

    def test_levels(self) -> None:
        self.assertIs(parse_commit_title("feat: x").level, BumpLevel.MINOR)
        self.assertIs(parse_commit_title("fix: x").level, BumpLevel.PATCH)
        self.assertIs(parse_commit_title("perf: x").level, BumpLevel.PATCH)
        for commit_type in sorted(KNOWN_TYPES - {"feat", "fix", "perf"}):
            with self.subTest(commit_type=commit_type):
                self.assertIs(parse_commit_title(f"{commit_type}: x").level, BumpLevel.NONE)
                self.assertIs(parse_commit_title(f"{commit_type}!: x").level, BumpLevel.MAJOR)

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "fix",
            "fix:",
            "fix: ",
            "fix:no space",
            "fix:  double space",
            "fix: trailing ",
            "fix: trailing newline\n",
            "fix: two\nlines",
            "fix: tab\there",
            "fix: carriage\rreturn",
            "fix: line" + chr(0x2028) + "separator",
            "fix: no-break" + chr(0xA0),
            "fix: zero" + chr(0x200B) + "width",
            "fix: trailing zero-width" + chr(0x200B),
            " fix: leading space",
            "fix (scope): x",
            "fix(): empty scope",
            "fix(sc ope): x",
            "fix(scope: x",
            "fix(a)(b): x",
            "fix!!: x",
            "fix !: x",
            "fi-x: x",
            "fix1: x",
            "Merge branch 'main'",
            "BREAKING CHANGE: x",
            "feature: x",
            "wip: x",
        ]
        for title in bad:
            with self.subTest(title=title):
                with self.assertRaises(SemverBumpError):
                    parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_empty_needs_no_bump(self) -> None:
        self.assertIs(bump_level([]), BumpLevel.NONE)
        self.assertIs(bump_level(iter(())), BumpLevel.NONE)

    def test_highest_level_wins_regardless_of_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c", "chore: d"]
        self.assertIs(bump_level(titles), BumpLevel.MINOR)
        self.assertIs(bump_level(reversed(titles)), BumpLevel.MINOR)
        self.assertIs(bump_level(titles + ["refactor!: e"]), BumpLevel.MAJOR)

    def test_error_reports_index(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, r"^titles\[1\]: "):
            bump_level(["fix: ok", "oops"])
        with self.assertRaisesRegex(TypeError, r"^titles\[0\]: "):
            bump_level([None])  # type: ignore[list-item]

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("fix: x")


class TestNextVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(bump("1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(bump("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bump("0.9.9", ["feat(x)!: a"]), "1.0.0")

    def test_no_bump_returns_current_unchanged(self) -> None:
        self.assertEqual(bump("1.2.3+build.1", []), "1.2.3+build.1")
        self.assertEqual(bump("1.2.3-rc.1", ["docs: a", "chore: b"], "rc"), "1.2.3-rc.1")

    def test_accepts_version_object(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0), ["fix: a"]), Version(1, 0, 1))

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(bump("1.2.3+sha.abc", ["fix: a"]), "1.2.4")

    def test_large_boundary_values(self) -> None:
        big = 2**63 - 1
        self.assertEqual(bump(f"{big}.{big}.{big}", ["fix: a"]), f"{big}.{big}.{big + 1}")

    def test_prerelease_is_finalised_when_it_covers_the_bump(self) -> None:
        self.assertEqual(bump("1.2.0-rc.1", ["fix: a"]), "1.2.0")
        self.assertEqual(bump("1.2.0-rc.1", ["feat: a"]), "1.2.0")
        self.assertEqual(bump("2.0.0-beta", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("1.2.3-rc.1", ["fix: a"]), "1.2.3")

    def test_prerelease_escalates_when_bump_exceeds_it(self) -> None:
        self.assertEqual(bump("1.2.3-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("1.2.0-rc.1", ["fix!: a"]), "2.0.0")

    def test_start_prerelease_line(self) -> None:
        self.assertEqual(bump("1.2.3", ["feat: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.2.3", ["feat!: a"], "alpha"), "2.0.0-alpha.1")

    def test_continue_prerelease_counter(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")
        self.assertEqual(bump("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_switch_prerelease_label_forward(self) -> None:
        self.assertEqual(bump("1.3.0-alpha.4", ["fix: a"], "beta"), "1.3.0-beta.1")

    def test_new_core_restarts_counter(self) -> None:
        self.assertEqual(bump("1.3.0-rc.2", ["feat!: a"], "rc"), "2.0.0-rc.1")

    def test_rejects_prerelease_going_backwards(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-beta.3", ["fix: a"], "alpha")
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.1.hotfix", ["fix: a"], "rc")

    def test_rejects_invalid_label(self) -> None:
        for label in ("", "1", "01", "rc.1", "r c", "rc\n", "r_c", "β"):
            with self.subTest(label=label):
                with self.assertRaises(SemverBumpError):
                    next_version("1.0.0", ["fix: a"], label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], 1)  # type: ignore[arg-type]

    def test_label_validated_even_without_bump(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", [], "rc.1")

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("v1.0.0", ["fix: a"])
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "not conventional"])
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")

    def test_deterministic(self) -> None:
        titles = ["feat(core): a", "fix: b", "docs: c"]
        results = {bump("0.4.1", list(order), "beta") for order in (titles, titles[::-1])}
        self.assertEqual(results, {"0.5.0-beta.1"})


if __name__ == "__main__":
    unittest.main()
