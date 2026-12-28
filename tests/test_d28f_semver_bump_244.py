import itertools
import unittest

from repo_ready.d28f_semver_bump_244 import (
    BumpLevel,
    BumpResult,
    CommitTitle,
    SemVerError,
    Version,
    bump_version,
    compare_versions,
    parse_commit_title,
)


def next_of(current: str, titles: list[str], **kwargs) -> str:
    return str(bump_version(current, titles, **kwargs).next_version)


class TestVersion(unittest.TestCase):
    def test_parse_round_trips(self) -> None:
        for text in ("0.0.0", "1.2.3", "10.20.30", "1.0.0-alpha.1", "1.0.0-0.3.7", "1.0.0-x-y.7z.92+build.01-a"):
            with self.subTest(text=text):
                self.assertEqual(str(Version.parse(text)), text)

    def test_parse_fields(self) -> None:
        version = Version.parse("1.2.3-rc.1+sha.abc")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("sha", "abc")))
        self.assertTrue(version.is_prerelease)
        self.assertFalse(Version.parse("1.2.3").is_prerelease)

    def test_large_numbers(self) -> None:
        big = 2**64
        self.assertEqual(Version.parse(f"{big}.0.0").major, big)

    def test_parse_rejects_malformed(self) -> None:
        bad = [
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
            "-1.2.3",
            "1.2.3-",
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3+",
            "1.2.3+a..b",
            "1.2.3-rc_1",
            "1.2.3-é",
            "a.b.c",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemVerError):
                Version.parse(text)

    def test_parse_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", Version(1, 2, 3)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                Version.parse(value)

    def test_constructor_validates_fields(self) -> None:
        with self.assertRaises(SemVerError):
            Version(-1, 0, 0)
        with self.assertRaises(TypeError):
            Version(True, 0, 0)
        with self.assertRaises(TypeError):
            Version(1, 0, "0")
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])
        with self.assertRaises(SemVerError):
            Version(1, 0, 0, ("01",))
        with self.assertRaises(SemVerError):
            Version(1, 0, 0, (), ("",))

    def test_precedence_follows_spec(self) -> None:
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
        versions = [Version.parse(text) for text in ordered]
        for left, right in itertools.combinations(versions, 2):
            with self.subTest(left=str(left), right=str(right)):
                self.assertEqual(compare_versions(left, right), -1)
                self.assertEqual(compare_versions(right, left), 1)
        shuffled = list(reversed(versions))
        self.assertEqual(sorted(shuffled, key=Version.precedence_key), versions)

    def test_build_metadata_ignored_for_precedence(self) -> None:
        left, right = Version.parse("1.0.0+a"), Version.parse("1.0.0+b")
        self.assertEqual(compare_versions(left, right), 0)
        self.assertNotEqual(left, right)


class TestParseCommitTitle(unittest.TestCase):
    def test_parses_parts(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            CommitTitle(type="feat", scope="api", breaking=True, subject="drop v1 endpoints"),
        )
        self.assertEqual(
            parse_commit_title("  Fix: handle empty rows \n"),
            CommitTitle(type="fix", scope=None, breaking=False, subject="handle empty rows"),
        )

    def test_levels(self) -> None:
        cases = {
            "feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "perf(db): x": BumpLevel.PATCH,
            "docs: x": BumpLevel.NONE,
            "chore(deps): x": BumpLevel.NONE,
            "chore!: x": BumpLevel.MAJOR,
            "FEAT: x": BumpLevel.MINOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).level, level)

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "   ",
            "feat",
            "feat:",
            "feat: ",
            "feat:missing space",
            "feat :x",
            "feat(): x",
            "feat( ): x",
            "feat(a(b)): x",
            "feat!(api): x",
            "1feat: x",
            "feat: line one\nline two",
            "Merge branch 'main'",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemVerError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)


class TestBumpVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(next_of("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_of("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_of("1.2.3", ["fix: a", "feat!: b"]), "2.0.0")
        self.assertEqual(next_of("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(next_of("0.9.9", ["refactor(core)!: b"]), "1.0.0")

    def test_result_fields(self) -> None:
        result = bump_version("1.2.3+build.5", ["docs: a", "feat(cli): b"])
        self.assertIsInstance(result, BumpResult)
        self.assertEqual(result.current, Version(1, 2, 3, (), ("build", "5")))
        self.assertEqual(result.next_version, Version(1, 3, 0))
        self.assertIs(result.level, BumpLevel.MINOR)
        self.assertEqual([commit.type for commit in result.commits], ["docs", "feat"])
        self.assertEqual(result.skipped, ())
        self.assertTrue(result.changed)

    def test_accepts_version_instance_and_generator(self) -> None:
        result = bump_version(Version(2, 0, 0), (title for title in ["fix: a"]))
        self.assertEqual(str(result.next_version), "2.0.1")

    def test_no_release_for_empty_or_non_releasing_commits(self) -> None:
        for titles in ([], ["docs: a", "chore: b", "ci: c"]):
            with self.subTest(titles=titles):
                result = bump_version("1.2.3-rc.1", titles, prerelease="rc")
                self.assertIs(result.level, BumpLevel.NONE)
                self.assertEqual(str(result.next_version), "1.2.3-rc.1")
                self.assertFalse(result.changed)

    def test_order_independent(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c", "perf: d"]
        results = {next_of("3.4.5", list(perm)) for perm in itertools.permutations(titles)}
        self.assertEqual(results, {"3.5.0"})
        self.assertEqual(bump_version("1.0.0", titles), bump_version("1.0.0", titles))

    def test_start_prerelease(self) -> None:
        self.assertEqual(next_of("1.2.3", ["fix: a"], prerelease="rc"), "1.2.4-rc.1")
        self.assertEqual(next_of("1.2.3", ["feat: a"], prerelease="beta"), "1.3.0-beta.1")
        self.assertEqual(next_of("1.2.3", ["feat!: a"], prerelease="alpha"), "2.0.0-alpha.1")

    def test_continue_prerelease(self) -> None:
        self.assertEqual(next_of("1.3.0-rc.1", ["fix: a"], prerelease="rc"), "1.3.0-rc.2")
        self.assertEqual(next_of("1.3.0-rc.9", ["feat: a"], prerelease="rc"), "1.3.0-rc.10")
        self.assertEqual(next_of("2.0.0-rc.1", ["feat!: a"], prerelease="rc"), "2.0.0-rc.2")

    def test_prerelease_escalates_past_pending_level(self) -> None:
        self.assertEqual(next_of("1.2.4-rc.2", ["feat: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(next_of("1.3.0-rc.2", ["fix!: a"], prerelease="rc"), "2.0.0-rc.1")

    def test_prerelease_label_change(self) -> None:
        self.assertEqual(next_of("1.3.0-alpha.4", ["fix: a"], prerelease="beta"), "1.3.0-beta.1")
        self.assertEqual(next_of("1.3.0-rc", ["fix: a"], prerelease="rc"), "1.3.0-rc.1")
        with self.assertRaises(SemVerError):
            bump_version("1.3.0-rc.1", ["fix: a"], prerelease="alpha")

    def test_release_from_prerelease(self) -> None:
        self.assertEqual(next_of("1.3.0-rc.3", ["fix: a"]), "1.3.0")
        self.assertEqual(next_of("1.3.0-rc.3", ["feat: a"]), "1.3.0")
        self.assertEqual(next_of("2.0.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(next_of("1.2.4-rc.1", ["fix: a"]), "1.2.4")
        self.assertEqual(next_of("1.2.4-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(next_of("1.3.0-rc.1+b.7", ["feat!: a"]), "2.0.0")

    def test_strict_rejects_malformed_titles(self) -> None:
        with self.assertRaises(SemVerError):
            bump_version("1.0.0", ["fix: a", "oops"])
        with self.assertRaises(TypeError):
            bump_version("1.0.0", ["fix: a", None])

    def test_lenient_skips_malformed_titles_in_order(self) -> None:
        result = bump_version("1.0.0", ["zzz", "fix: a", "", None, "Merge pull request #1"], strict=False)
        self.assertEqual(result.skipped, ("zzz", "", "None", "Merge pull request #1"))
        self.assertEqual(str(result.next_version), "1.0.1")
        only_bad = bump_version("1.0.0", ["nope"], strict=False)
        self.assertFalse(only_bad.changed)
        self.assertEqual(only_bad.skipped, ("nope",))

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(SemVerError):
            bump_version("1.0", ["fix: a"])
        with self.assertRaises(TypeError):
            bump_version(100, ["fix: a"])
        with self.assertRaises(TypeError):
            bump_version("1.0.0", "fix: a")
        with self.assertRaises(TypeError):
            bump_version("1.0.0", None)
        with self.assertRaises(TypeError):
            bump_version("1.0.0", ["fix: a"], strict="yes")
        for label in ("", "1", "rc.1", "rc 1", "r_c", 5):
            with self.subTest(label=label), self.assertRaises(SemVerError):
                bump_version("1.0.0", ["fix: a"], prerelease=label)


if __name__ == "__main__":
    unittest.main()
