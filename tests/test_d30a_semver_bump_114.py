import dataclasses
import unittest

from repo_ready.d30a_semver_bump_114 import (
    BumpLevel,
    BumpResult,
    CommitTitle,
    SemverBumpError,
    Version,
    bump_level,
    compare_versions,
    next_version,
    parse_commit_title,
    sort_versions,
)


def bump(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(next_version(current, titles, prerelease=prerelease).next)


class TestVersionParse(unittest.TestCase):
    def test_round_trip(self) -> None:
        for text in (
            "0.0.0",
            "1.2.3",
            "10.20.30",
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-0.3.7",
            "1.0.0-x-y-z.--",
            "1.0.0-rc.1+build.123",
            "1.0.0+20130313144700",
            "1.0.0+001",
            "99999999999999999999.0.0",
        ):
            with self.subTest(text=text):
                self.assertEqual(str(Version.parse(text)), text)

    def test_fields(self) -> None:
        version = Version.parse("1.2.3-rc.1+sha.abc")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("sha", "abc")))
        self.assertTrue(version.is_prerelease)
        self.assertFalse(Version.parse("1.2.3").is_prerelease)

    def test_rejects_malformed(self) -> None:
        for text in (
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "-1.2.3",
            "1.2.3-",
            "1.2.3+",
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3-rc.",
            "1.2.3+build..1",
            "1.2.3-rc_1",
            "1.2.3-é",
            "1.2.٣",
        ):
            with self.subTest(text=text):
                with self.assertRaises(SemverBumpError):
                    Version.parse(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3"):
            with self.subTest(value=value):
                with self.assertRaises(SemverBumpError):
                    Version.parse(value)  # type: ignore[arg-type]

    def test_constructor_validation(self) -> None:
        bad_args = (
            (-1, 0, 0),
            (0, -1, 0),
            (0, 0, -1),
            (True, 0, 0),
            (1.0, 0, 0),
            ("1", 0, 0),
            (1, 0, 0, ["rc"]),
            (1, 0, 0, ("",)),
            (1, 0, 0, ("01",)),
            (1, 0, 0, ("rc", 1)),
            (1, 0, 0, (), ("a b",)),
            (1, 0, 0, (), ("",)),
        )
        for args in bad_args:
            with self.subTest(args=args):
                with self.assertRaises(SemverBumpError):
                    Version(*args)  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SemverBumpError, ValueError))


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
        versions = [Version.parse(text) for text in ordered]
        for low, high in zip(versions, versions[1:]):
            with self.subTest(low=str(low), high=str(high)):
                self.assertEqual(compare_versions(low, high), -1)
                self.assertEqual(compare_versions(high, low), 1)
        shuffled = list(reversed(versions[::2])) + versions[1::2]
        self.assertEqual([str(v) for v in sort_versions(shuffled)], ordered)

    def test_build_metadata_ignored_for_precedence(self) -> None:
        a, b = Version.parse("1.0.0+b"), Version.parse("1.0.0+a")
        self.assertEqual(compare_versions(a, b), 0)
        self.assertEqual(sort_versions([a, b]), [b, a])
        self.assertEqual(sort_versions([b, a]), [b, a])

    def test_sort_empty(self) -> None:
        self.assertEqual(sort_versions([]), [])


class TestCommitTitle(unittest.TestCase):
    def test_parse_full(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            CommitTitle("feat", "api", True, "drop v1 endpoints"),
        )

    def test_parse_minimal_and_case(self) -> None:
        commit = parse_commit_title("FIX: x")
        self.assertEqual(commit, CommitTitle("fix", None, False, "x"))
        self.assertEqual(commit.level, BumpLevel.PATCH)

    def test_levels(self) -> None:
        cases = {
            "feat: a": BumpLevel.MINOR,
            "fix: a": BumpLevel.PATCH,
            "perf(db): a": BumpLevel.PATCH,
            "docs: a": BumpLevel.NONE,
            "chore(deps): a": BumpLevel.NONE,
            "docs!: a": BumpLevel.MAJOR,
            "refactor(core)!: a": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertEqual(parse_commit_title(title).level, level)

    def test_scope_characters(self) -> None:
        self.assertEqual(parse_commit_title("fix(ui/button-v2.x_y): a").scope, "ui/button-v2.x_y")

    def test_rejects_malformed(self) -> None:
        for title in (
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:no space",
            "feat:  double space",
            "feat: trailing ",
            "feat: trailing newline\n",
            "feat: two\nlines",
            "feat: carriage\rreturn",
            "feat: tab\tinside",
            "feat: vertical\x0btab",
            "feat: line\N{LINE SEPARATOR}separator",
            "feat: next\x85line",
            "feat: nul\x00byte",
            " feat: leading space",
            "feat (api): space before scope",
            "feat(): empty scope",
            "feat(api: unclosed",
            "feat(a)(b): two scopes",
            "feat(-x): bad scope start",
            "feat!!: double bang",
            "feat!(api): bang before scope",
            "feat2: digit in type",
            "fe_at: underscore",
            ": no type",
        ):
            with self.subTest(title=title):
                with self.assertRaises(SemverBumpError):
                    parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(bump_level([]), BumpLevel.NONE)

    def test_highest_wins(self) -> None:
        self.assertEqual(bump_level(["fix: a", "docs: b"]), BumpLevel.PATCH)
        self.assertEqual(bump_level(["fix: a", "feat: b", "fix: c"]), BumpLevel.MINOR)
        self.assertEqual(bump_level(["feat: a", "fix!: b"]), BumpLevel.MAJOR)

    def test_accepts_generator(self) -> None:
        self.assertEqual(bump_level(t for t in ["feat: a"]), BumpLevel.MINOR)

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            bump_level(["feat: ok", "oops"])
        self.assertTrue(str(ctx.exception).startswith("titles[1]: "))

    def test_rejects_single_string(self) -> None:
        for value in ("feat: a", b"feat: a"):
            with self.subTest(value=value):
                with self.assertRaises(SemverBumpError):
                    bump_level(value)  # type: ignore[arg-type]

    def test_rejects_non_string_record(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            bump_level(["fix: a", 3])  # type: ignore[list-item]
        self.assertIn("titles[1]", str(ctx.exception))


class TestNextVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        cases = [
            ("1.2.3", ["fix: a"], "1.2.4"),
            ("1.2.3", ["perf: a"], "1.2.4"),
            ("1.2.3", ["feat: a"], "1.3.0"),
            ("1.2.3", ["feat!: a"], "2.0.0"),
            ("1.2.3", ["fix: a", "feat: b"], "1.3.0"),
            ("0.0.0", ["fix: a"], "0.0.1"),
            ("0.9.9", ["feat: a"], "0.10.0"),
            ("0.1.0", ["chore!: a"], "1.0.0"),
            ("1.2.3+build.7", ["fix: a"], "1.2.4"),
        ]
        for current, titles, expected in cases:
            with self.subTest(current=current, titles=titles):
                self.assertEqual(bump(current, titles), expected)

    def test_no_releasable_commits(self) -> None:
        for titles in ([], ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                result = next_version("1.2.3-rc.1+b", titles, prerelease="rc")
                self.assertEqual(result.level, BumpLevel.NONE)
                self.assertEqual(result.next, result.current)
                self.assertEqual(result.triggers, ())
                self.assertFalse(result.changed)

    def test_result_fields_and_trigger_order(self) -> None:
        result = next_version(Version(1, 0, 0), ["feat(b): two", "fix: x", "feat(a): one"])
        self.assertIsInstance(result, BumpResult)
        self.assertEqual(result.current, Version(1, 0, 0))
        self.assertEqual(result.next, Version(1, 1, 0))
        self.assertEqual(result.level, BumpLevel.MINOR)
        self.assertEqual([t.scope for t in result.triggers], ["b", "a"])
        self.assertTrue(result.changed)

    def test_finalise_prerelease(self) -> None:
        cases = [
            ("1.2.0-rc.1", ["fix: a"], "1.2.0"),
            ("1.2.0-rc.1", ["feat: a"], "1.2.0"),
            ("1.2.0-rc.1", ["feat!: a"], "2.0.0"),
            ("2.0.0-rc.1", ["feat!: a"], "2.0.0"),
            ("1.2.3-rc.1", ["feat: a"], "1.3.0"),
            ("1.2.3-rc.1", ["fix: a"], "1.2.3"),
        ]
        for current, titles, expected in cases:
            with self.subTest(current=current, titles=titles):
                self.assertEqual(bump(current, titles), expected)

    def test_start_prerelease(self) -> None:
        self.assertEqual(bump("1.2.3", ["feat: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.2.3", ["fix!: a"], "beta"), "2.0.0-beta.1")
        self.assertEqual(bump("1.2.3", ["fix: a"], "alpha"), "1.2.4-alpha.1")

    def test_continue_prerelease(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")
        self.assertEqual(bump("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.3.0-alpha.4", ["fix: a"], "beta"), "1.3.0-beta.1")

    def test_prerelease_escalates_when_bump_exceeds_target(self) -> None:
        self.assertEqual(bump("1.2.1-rc.3", ["feat: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.3.0-rc.3", ["feat!: a"], "rc"), "2.0.0-rc.1")

    def test_prerelease_label_that_sorts_lower_is_refused(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-beta.1", ["fix: a"], prerelease="alpha")

    def test_prerelease_without_numeric_counter_is_refused(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.x", ["fix: a"], prerelease="rc")

    def test_invalid_prerelease_label(self) -> None:
        for label in ("", "1", "01", "rc.1", "rc 1", "rc\n", "é", 5):
            with self.subTest(label=label):
                with self.assertRaises(SemverBumpError):
                    next_version("1.0.0", ["fix: a"], prerelease=label)  # type: ignore[arg-type]

    def test_invalid_current(self) -> None:
        for current in ("1.0", "v1.0.0", "1.0.0\n", None, (1, 0, 0)):
            with self.subTest(current=current):
                with self.assertRaises(SemverBumpError):
                    next_version(current, ["fix: a"])  # type: ignore[arg-type]

    def test_malformed_title_fails_whole_call(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            next_version("1.0.0", ["feat!: a", "not conventional"])
        self.assertTrue(str(ctx.exception).startswith("titles[1]: "))

    def test_deterministic(self) -> None:
        titles = ["fix: a", "feat(x): b", "docs: c", "feat(y): d"]
        first = next_version("0.4.2", titles, prerelease="rc")
        self.assertEqual(first, next_version("0.4.2", list(titles), prerelease="rc"))
        self.assertEqual(str(first.next), "0.5.0-rc.1")


if __name__ == "__main__":
    unittest.main()
