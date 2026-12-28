import dataclasses
import itertools
import unittest

from repo_ready.d28f_semver_bump_074 import (
    BumpLevel,
    CommitTitle,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
)


def bump(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(next_version(current, titles, prerelease))


class TestParseVersion(unittest.TestCase):
    def test_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.7")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "7")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.7")
        self.assertEqual(version.core, (1, 2, 3))

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        huge = "9" * 40
        self.assertEqual(parse_version(f"{huge}.0.0").major, int(huge))
        self.assertEqual(parse_version("1.0.0-0").prerelease, ("0",))
        self.assertEqual(parse_version("1.0.0-0a.x-y").prerelease, ("0a", "x-y"))
        self.assertEqual(parse_version("1.0.0+001").build, ("001",))

    def test_malformed_versions(self) -> None:
        for text in [
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            " 1.2.3",
            "1.2.3\n",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "1.2.3-",
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3+",
            "1.2.3-rc_1",
            "-1.2.3",
        ]:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(123)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SemverBumpError, ValueError))

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parse_version("1.0.0").major = 2  # type: ignore[misc]


class TestPrecedence(unittest.TestCase):
    def test_spec_ordering(self) -> None:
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
        for permutation in [ordered[::-1], sorted(ordered), ordered[3:] + ordered[:3]]:
            versions = sorted((parse_version(v) for v in permutation), key=Version.precedence_key)
            self.assertEqual([str(v) for v in versions], ordered)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(
            parse_version("1.0.0+a").precedence_key(), parse_version("1.0.0+b").precedence_key()
        )


class TestParseCommitTitle(unittest.TestCase):
    def test_full_title(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            CommitTitle("feat", "api", True, "drop v1 endpoints"),
        )

    def test_minimal_title(self) -> None:
        title = parse_commit_title("fix: handle empty input")
        self.assertEqual(title, CommitTitle("fix", None, False, "handle empty input"))
        self.assertEqual(title.level, BumpLevel.PATCH)

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: x").type, "feat")

    def test_levels(self) -> None:
        cases = {
            "feat: a": BumpLevel.MINOR,
            "fix: a": BumpLevel.PATCH,
            "perf: a": BumpLevel.PATCH,
            "docs: a": BumpLevel.NONE,
            "chore(deps): a": BumpLevel.NONE,
            "docs!: a": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertEqual(parse_commit_title(title).level, level)

    def test_malformed_titles(self) -> None:
        for title in [
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:no space",
            "feat:  double space",
            "feat(): empty scope",
            "feat(a b): spaced scope",
            "feat(api: unclosed",
            "feat!(api): wrong order",
            " feat: leading space",
            "fix: trailing newline\n",
            "fe-at: punctuation",
            "Merge branch 'main'",
        ]:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(bump_level([]), BumpLevel.NONE)

    def test_strongest_wins_regardless_of_order(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        for permutation in itertools.permutations(titles):
            self.assertEqual(bump_level(permutation), BumpLevel.MINOR)

    def test_accepts_generators(self) -> None:
        self.assertEqual(bump_level(t for t in ["refactor!: x"]), BumpLevel.MAJOR)

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            bump_level(["fix: a", "oops"])
        self.assertEqual(str(ctx.exception), "titles[1]: not a conventional commit title: 'oops'")

    def test_non_string_record(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            bump_level(["fix: a", 3])  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "titles[1]: commit title must be a string")

    def test_rejects_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("fix: a")


class TestNextVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(bump("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bump("0.9.9", ["fix(core)!: a"]), "1.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        current = parse_version("1.2.3+build.1")
        self.assertIs(next_version(current, []), current)
        self.assertIs(next_version(current, ["docs: a", "chore: b"], prerelease="rc"), current)

    def test_accepts_version_instance_and_drops_build(self) -> None:
        result = next_version(Version(1, 0, 0, build=("sha", "abc")), ["fix: a"])
        self.assertEqual(result, Version(1, 0, 1))

    def test_large_numbers(self) -> None:
        huge = 10**30
        self.assertEqual(bump(f"{huge}.0.0", ["feat!: a"]), f"{huge + 1}.0.0")

    def test_start_prerelease(self) -> None:
        self.assertEqual(bump("1.2.3", ["feat: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.2.3", ["fix!: a"], "beta"), "2.0.0-beta.1")

    def test_increment_prerelease_counter(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")
        self.assertEqual(bump("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_switch_prerelease_label_upwards(self) -> None:
        self.assertEqual(bump("1.3.0-beta.4", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_finalize_prerelease(self) -> None:
        self.assertEqual(bump("1.3.0-rc.2", ["fix: a"]), "1.3.0")
        self.assertEqual(bump("1.3.0-rc.2", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("2.0.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("1.2.4-rc.1", ["fix: a"]), "1.2.4")

    def test_prerelease_escalates_when_bump_is_stronger(self) -> None:
        self.assertEqual(bump("1.2.4-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("1.3.0-rc.1", ["feat!: a"], "rc"), "2.0.0-rc.1")

    def test_rejects_downgrading_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            bump("1.3.0-rc.1", ["fix: a"], "beta")
        self.assertEqual(str(ctx.exception), "1.3.0-beta.1 would not be newer than 1.3.0-rc.1")

    def test_deterministic(self) -> None:
        titles = ["docs: a", "fix: b", "feat(x): c"]
        results = {bump("0.4.1", list(p), "alpha") for p in itertools.permutations(titles)}
        self.assertEqual(results, {"0.5.0-alpha.1"})

    def test_invalid_prerelease(self) -> None:
        for label in ["", "1", "rc.1", "rc_1", "rc ", "+rc"]:
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], 1)  # type: ignore[arg-type]

    def test_invalid_current(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("v1.0.0", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version((1, 0, 0), ["fix: a"])  # type: ignore[arg-type]

    def test_invalid_titles(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "wip"])
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")


if __name__ == "__main__":
    unittest.main()
