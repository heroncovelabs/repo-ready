import dataclasses
import unittest

from repo_ready.d28f_semver_bump_134 import (
    BumpLevel,
    BumpResult,
    CommitTitle,
    SemverBumpError,
    Version,
    bump_version,
    parse_commit_title,
)


def next_of(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(bump_version(current, titles, prerelease).next)


class TestVersion(unittest.TestCase):
    def test_parse_full_version(self) -> None:
        version = Version.parse("1.2.3-rc.1+build.7")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "7")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.7")

    def test_round_trip(self) -> None:
        for text in ("0.0.0", "10.20.30", "1.0.0-alpha", "1.0.0-0.3.7", "1.0.0+001", "1.0.0-x-y.z--"):
            self.assertEqual(str(Version.parse(text)), text)

    def test_large_numbers(self) -> None:
        big = "9" * 40
        self.assertEqual(Version.parse(f"{big}.0.0").major, int(big))

    def test_rejects_malformed(self) -> None:
        for text in (
            "",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            "01.2.3",
            "1.02.3",
            "1.2.3-",
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3+",
            "1.2.3+a..b",
            " 1.2.3",
            "1.2.3\n",
            "-1.2.3",
            "1.2.3-ünï",
        ):
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                Version.parse(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version.parse(123)

    def test_constructor_validation(self) -> None:
        for args in ((-1, 0, 0), (True, 0, 0), (1.0, 0, 0), (1, 0, 0, ["rc"]), (1, 0, 0, ("01",)), (1, 0, 0, (), ("",))):
            with self.subTest(args=args), self.assertRaises(SemverBumpError):
                Version(*args)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            Version.parse("nope")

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
        shuffled = list(reversed(ordered))
        result = sorted((Version.parse(v) for v in shuffled), key=lambda v: v.precedence_key)
        self.assertEqual([str(v) for v in result], ordered)

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(
            Version.parse("1.0.0+a").precedence_key, Version.parse("1.0.0+b").precedence_key
        )

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]


class TestParseCommitTitle(unittest.TestCase):
    def test_full_title(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            CommitTitle("feat", "api", True, "drop v1 endpoints"),
        )

    def test_type_is_lowercased(self) -> None:
        commit = parse_commit_title("FIX: crash")
        self.assertEqual((commit.type, commit.scope, commit.level), ("fix", None, BumpLevel.PATCH))

    def test_levels(self) -> None:
        cases = {
            "feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "perf: x": BumpLevel.PATCH,
            "docs: x": BumpLevel.NONE,
            "chore(deps): x": BumpLevel.NONE,
            "custom-type: x": BumpLevel.NONE,
            "docs!: x": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertEqual(parse_commit_title(title).level, level)

    def test_rejects_malformed(self) -> None:
        for title in (
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:missing space",
            "feat():  x",
            "feat(): x",
            "feat(a b): x",
            "feat(a)(b): x",
            "1feat: x",
            " feat: x",
            "feat!!: x",
            "feat: line\nbody",
            "Merge branch 'main'",
        ):
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title(None)


class TestBumpVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(next_of("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_of("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_of("1.2.3", ["feat: b", "refactor!: c"]), "2.0.0")

    def test_result_fields(self) -> None:
        titles = ["fix: a", "feat(ui): b", "docs: c", "feat: d"]
        result = bump_version("1.2.3", titles)
        self.assertEqual(
            result,
            BumpResult(Version(1, 2, 3), Version(1, 3, 0), BumpLevel.MINOR, ("feat(ui): b", "feat: d")),
        )
        self.assertTrue(result.changed)

    def test_accepts_version_instance_and_generator(self) -> None:
        result = bump_version(Version(1, 0, 0), (t for t in ["perf: faster"]))
        self.assertEqual(str(result.next), "1.0.1")

    def test_empty_and_non_release_commits_leave_version_unchanged(self) -> None:
        for titles in ([], ["docs: readme", "ci: tweak"]):
            with self.subTest(titles=titles):
                result = bump_version("1.2.3-rc.1+b5", titles, "rc")
                self.assertEqual(result.next, result.current)
                self.assertEqual((result.level, result.drivers), (BumpLevel.NONE, ()))
                self.assertFalse(result.changed)

    def test_initial_development_breaking_bumps_minor(self) -> None:
        result = bump_version("0.4.2", ["feat!: new api"])
        self.assertEqual((str(result.next), result.level), ("0.5.0", BumpLevel.MINOR))
        self.assertEqual(result.drivers, ("feat!: new api",))
        self.assertEqual(next_of("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(next_of("0.9.9", ["feat: a"]), "0.10.0")

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(next_of("1.2.3+sha.abc", ["fix: a"]), "1.2.4")

    def test_large_version_boundary(self) -> None:
        big = 2**64
        self.assertEqual(next_of(f"{big}.0.0", ["fix: a"]), f"{big}.0.1")


class TestPrerelease(unittest.TestCase):
    def test_start_prerelease(self) -> None:
        self.assertEqual(next_of("1.2.3", ["feat: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(next_of("1.2.3", ["fix!: a"], "beta"), "2.0.0-beta.1")

    def test_increment_same_channel(self) -> None:
        self.assertEqual(next_of("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(next_of("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")
        self.assertEqual(next_of("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_switch_to_later_channel(self) -> None:
        self.assertEqual(next_of("1.3.0-beta.4", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_bump_beyond_pending_release(self) -> None:
        self.assertEqual(next_of("1.2.4-rc.2", ["feat: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(next_of("1.3.0-rc.2", ["feat!: a"], "rc"), "2.0.0-rc.1")
        self.assertEqual(next_of("2.0.0-rc.2", ["feat!: a"], "rc"), "2.0.0-rc.3")

    def test_promote_pending_release(self) -> None:
        self.assertEqual(next_of("1.3.0-rc.2", ["fix: a"]), "1.3.0")
        self.assertEqual(next_of("1.3.0-rc.2", ["feat: a"]), "1.3.0")
        self.assertEqual(next_of("2.0.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(next_of("1.2.4-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(next_of("0.3.0-rc.1", ["feat!: a"]), "0.3.0")

    def test_backwards_channel_rejected(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            bump_version("1.3.0-rc.1", ["fix: a"], "beta")
        self.assertEqual(str(ctx.exception), "next version 1.3.0-beta.1 would not be greater than 1.3.0-rc.1")

    def test_non_numeric_counter_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_version("1.3.0-rc.final", ["fix: a"], "rc")

    def test_invalid_channel(self) -> None:
        for channel in ("", "1", "rc.1", "rc!", " rc", 7):
            with self.subTest(channel=channel), self.assertRaises(SemverBumpError):
                bump_version("1.0.0", ["fix: a"], channel)  # type: ignore[arg-type]


class TestBumpErrors(unittest.TestCase):
    def test_malformed_title_reports_index(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            bump_version("1.0.0", ["fix: a", "oops", "feat: b"])
        self.assertEqual(str(ctx.exception), "titles[1] is not a conventional commit title")

    def test_non_string_title(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            bump_version("1.0.0", ["fix: a", None])  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "titles[1] is not a conventional commit title")

    def test_titles_must_be_iterable_of_strings(self) -> None:
        for titles in ("fix: a", b"fix: a", 5, None):
            with self.subTest(titles=titles), self.assertRaises(SemverBumpError):
                bump_version("1.0.0", titles)  # type: ignore[arg-type]

    def test_invalid_current_version(self) -> None:
        for current in ("1.0", "v1.0.0", None):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                bump_version(current, ["fix: a"])  # type: ignore[arg-type]


class TestDeterminism(unittest.TestCase):
    def test_repeatable_and_order_independent_level(self) -> None:
        titles = ["docs: a", "feat: b", "fix: c", "feat(x): d"]
        first = bump_version("3.1.4", titles, "rc")
        self.assertEqual(first, bump_version("3.1.4", titles, "rc"))
        self.assertEqual(bump_version("3.1.4", list(reversed(titles)), "rc").next, first.next)
        self.assertEqual(first.drivers, ("feat: b", "feat(x): d"))

    def test_result_is_frozen(self) -> None:
        result = bump_version("1.0.0", [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.level = BumpLevel.MAJOR  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
