import dataclasses
import unittest

from repo_ready.d28f_semver_bump_014 import (
    BumpLevel,
    CommitTitle,
    SemverBumpError,
    Version,
    bump_version,
    compare_versions,
    parse_commit_title,
    parse_version,
)


def next_of(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(bump_version(current, titles, prerelease).next)


class TestParseVersion(unittest.TestCase):
    def test_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.7")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "7")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.7")
        self.assertEqual(version.core, (1, 2, 3))

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.{big}").major, big)
        self.assertEqual(parse_version("1.0.0+001").build, ("001",))
        self.assertEqual(parse_version("1.0.0-0").prerelease, ("0",))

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
            "1.2.03",
            "1.2.3-",
            "1.2.3-rc..1",
            "1.2.3-01",
            "1.2.3+",
            "1.2.3-r_c",
            "a.b.c",
        ):
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(123)  # type: ignore[arg-type]

    def test_version_validation(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("01",))

    def test_version_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parse_version("1.0.0").major = 2  # type: ignore[misc]


class TestCompareVersions(unittest.TestCase):
    def test_spec_precedence_chain(self) -> None:
        chain = [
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
        versions = [parse_version(text) for text in chain]
        for lower, higher in zip(versions, versions[1:]):
            with self.subTest(lower=str(lower), higher=str(higher)):
                self.assertEqual(compare_versions(lower, higher), -1)
                self.assertEqual(compare_versions(higher, lower), 1)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(
            compare_versions(parse_version("1.0.0+a"), parse_version("1.0.0+b")), 0
        )

    def test_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            compare_versions("1.0.0", parse_version("1.0.0"))  # type: ignore[arg-type]


class TestParseCommitTitle(unittest.TestCase):
    def test_happy_paths(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1"),
            CommitTitle("feat", "api", True, "drop v1"),
        )
        self.assertEqual(
            parse_commit_title("Fix: handle nulls"),
            CommitTitle("fix", None, False, "handle nulls"),
        )

    def test_levels(self) -> None:
        cases = {
            "feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "perf: x": BumpLevel.PATCH,
            "docs: x": BumpLevel.NONE,
            "chore(deps): x": BumpLevel.NONE,
            "custom: x": BumpLevel.NONE,
            "docs!: x": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).level, level)

    def test_malformed(self) -> None:
        for title in (
            "",
            "   ",
            "update readme",
            "feat:missing space",
            "feat: ",
            "feat:  leading space",
            "feat: trailing space ",
            "feat(): empty scope",
            "feat(a b): spaced scope",
            "feat!!: double bang",
            "fe at: x",
            "feat1: x",
            " feat: x",
            "feat: line one\nline two",
            "feat: trailing newline\n",
        ):
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestBumpRelease(unittest.TestCase):
    def test_levels(self) -> None:
        self.assertEqual(next_of("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_of("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_of("1.2.3", ["feat: b", "fix(x)!: c"]), "2.0.0")
        self.assertEqual(next_of("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(next_of("0.9.9", ["refactor!: a"]), "1.0.0")

    def test_empty_and_non_releasable(self) -> None:
        for titles in ([], ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                result = bump_version("1.2.3+meta", titles)
                self.assertIs(result.level, BumpLevel.NONE)
                self.assertEqual(result.next, result.current)
                self.assertEqual(result.triggers, ())

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(next_of("1.2.3+sha.abc", ["fix: a"]), "1.2.4")

    def test_accepts_version_and_generator(self) -> None:
        current = Version(1, 0, 0)
        result = bump_version(current, (t for t in ["feat: a"]))
        self.assertEqual(result.next, Version(1, 1, 0))
        self.assertIs(result.current, current)

    def test_commits_and_triggers_keep_input_order(self) -> None:
        titles = ["feat(b): two", "fix: one", "feat(a): three", "docs: four"]
        result = bump_version("1.0.0", titles)
        self.assertEqual([c.description for c in result.commits], ["two", "one", "three", "four"])
        self.assertEqual([c.scope for c in result.triggers], ["b", "a"])
        self.assertEqual(result, bump_version("1.0.0", titles))

    def test_large_numbers(self) -> None:
        big = 10**20
        self.assertEqual(next_of(f"{big}.0.0", ["feat!: a"]), f"{big + 1}.0.0")


class TestBumpFromPrerelease(unittest.TestCase):
    def test_release_satisfied_core(self) -> None:
        self.assertEqual(next_of("2.0.0-rc.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(next_of("1.3.0-beta", ["feat: a"]), "1.3.0")
        self.assertEqual(next_of("1.2.4-rc.1", ["fix: a"]), "1.2.4")

    def test_bump_unsatisfied_core(self) -> None:
        self.assertEqual(next_of("1.2.4-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(next_of("1.3.0-rc.1", ["feat!: a"]), "2.0.0")

    def test_start_prerelease(self) -> None:
        self.assertEqual(next_of("1.2.3", ["feat: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(next_of("1.2.3", ["fix: a"], "beta.x"), "1.2.4-beta.x.1")

    def test_increment_counter(self) -> None:
        self.assertEqual(next_of("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(next_of("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")

    def test_new_core_restarts_counter(self) -> None:
        self.assertEqual(next_of("1.2.4-rc.5", ["feat: a"], "rc"), "1.3.0-rc.1")

    def test_switch_label_forward(self) -> None:
        self.assertEqual(next_of("1.3.0-beta.4", ["fix: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(next_of("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_switch_label_backward_rejected(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, "higher precedence"):
            bump_version("1.3.0-beta.1", ["fix: a"], "alpha")

    def test_no_release_keeps_prerelease(self) -> None:
        self.assertEqual(next_of("1.3.0-rc.1", ["docs: a"], "rc"), "1.3.0-rc.1")


class TestBumpErrors(unittest.TestCase):
    def test_malformed_title_reports_index(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, r"^commit 1: invalid conventional"):
            bump_version("1.0.0", ["fix: a", "oops"])

    def test_non_string_title_reports_index(self) -> None:
        with self.assertRaisesRegex(TypeError, r"^commit 0: "):
            bump_version("1.0.0", [None])  # type: ignore[list-item]

    def test_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            bump_version("1.0.0", "fix: a")

    def test_bad_current(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_version("v1.0.0", ["fix: a"])
        with self.assertRaises(TypeError):
            bump_version(1, ["fix: a"])  # type: ignore[arg-type]

    def test_bad_prerelease_label(self) -> None:
        for label in ("", "rc..1", "r c", "01", "rc+1"):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                bump_version("1.0.0", ["fix: a"], label)
        with self.assertRaises(TypeError):
            bump_version("1.0.0", ["fix: a"], 1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
