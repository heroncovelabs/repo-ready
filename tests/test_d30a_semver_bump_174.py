import dataclasses
import unittest

from repo_ready.d30a_semver_bump_174 import (
    BumpLevel,
    CommitTitle,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
)


class TestParseVersion(unittest.TestCase):
    def test_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")
        self.assertEqual(version.core, Version(1, 2, 3))

    def test_boundaries(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = "99999999999999999999"
        self.assertEqual(parse_version(f"{big}.0.0").major, int(big))
        self.assertEqual(parse_version("1.0.0-0").prerelease, ("0",))
        self.assertEqual(parse_version("1.0.0-0a.-x").prerelease, ("0a", "-x"))
        self.assertEqual(parse_version("1.0.0+001").build, ("001",))

    def test_malformed(self) -> None:
        for text in [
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
            "1.2.3-rc..1",
            "1.2.3-rc.",
            "1.2.3-.rc",
            "1.2.3-01",
            "1.2.3-rc.01",
            "1.2.3+a..b",
            "1.2.3-r_c",
            "1.2.3-ünï",
            "1.2.3-rc+",
            "１.2.3",
        ]:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_non_string(self) -> None:
        for value in [None, 1, b"1.2.3", Version(1, 2, 3)]:
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("nope")


class TestVersion(unittest.TestCase):
    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]

    def test_invalid_construction(self) -> None:
        for args in [
            (-1, 0, 0),
            (1, -1, 0),
            (1, 0, -1),
            (True, 0, 0),
            (1.0, 0, 0),
            ("1", 0, 0),
            (1, 0, 0, ("01",)),
            (1, 0, 0, ("",)),
            (1, 0, 0, ["rc"]),
            (1, 0, 0, (), ("a.b",)),
            (1, 0, 0, (), (1,)),
        ]:
            with self.subTest(args=args), self.assertRaises(SemverBumpError):
                Version(*args)  # type: ignore[arg-type]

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
            "10.0.0",
        ]
        shuffled = [ordered[i] for i in (7, 3, 11, 0, 5, 9, 1, 10, 4, 8, 2, 6)]
        result = sorted((parse_version(v) for v in shuffled), key=lambda v: v.precedence_key)
        self.assertEqual([str(v) for v in result], ordered)

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(
            parse_version("1.0.0+a").precedence_key, parse_version("1.0.0+b").precedence_key
        )


class TestParseCommitTitle(unittest.TestCase):
    def test_plain(self) -> None:
        self.assertEqual(
            parse_commit_title("fix: handle empty input"),
            CommitTitle("fix", None, False, "handle empty input"),
        )

    def test_scope_and_breaking(self) -> None:
        title = parse_commit_title("feat(api/v2)!: drop legacy endpoints")
        self.assertEqual(title, CommitTitle("feat", "api/v2", True, "drop legacy endpoints"))
        self.assertIs(title.level, BumpLevel.MAJOR)

    def test_levels(self) -> None:
        cases = {
            "feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "perf(core): x": BumpLevel.PATCH,
            "docs: x": BumpLevel.NONE,
            "chore!: x": BumpLevel.MAJOR,
            "refactor: x": BumpLevel.NONE,
        }
        for text, level in cases.items():
            with self.subTest(text=text):
                self.assertIs(parse_commit_title(text).level, level)

    def test_malformed(self) -> None:
        for text in [
            "",
            "fix",
            "fix:",
            "fix: ",
            "fix:desc",
            "fix:  desc",
            "fix: desc ",
            "fix: desc\n",
            "fix: line one\nline two",
            "fix: tab\there",
            "fix: carriage\r",
            "fix:\tdesc",
            " fix: desc",
            "Fix: desc",
            "FEAT: desc",
            "fi x: desc",
            "fix(): desc",
            "fix(scope: desc",
            "fix(scope)): desc",
            "fix( scope): desc",
            "fix(-scope): desc",
            "fix!!: desc",
            "fix!(scope): desc",
            "fix : desc",
            "feat2: desc",
            ": desc",
            "(scope): desc",
        ]:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_commit_title(text)

    def test_non_string(self) -> None:
        for value in [None, 3, b"fix: x"]:
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_commit_title(value)  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertIs(bump_level([]), BumpLevel.NONE)
        self.assertIs(bump_level(iter(())), BumpLevel.NONE)

    def test_strongest_wins_regardless_of_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c", "chore: d"]
        self.assertIs(bump_level(titles), BumpLevel.MINOR)
        self.assertIs(bump_level(reversed(titles)), BumpLevel.MINOR)
        self.assertIs(bump_level(titles + ["refactor!: e"]), BumpLevel.MAJOR)

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_level(["feat: ok", "not a commit"])
        with self.assertRaises(TypeError):
            bump_level(["feat: ok", None])  # type: ignore[list-item]

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("feat: x")


class TestNextVersion(unittest.TestCase):
    def check(self, current: str, titles: list[str], expected: str, **kwargs: str) -> None:
        self.assertEqual(str(next_version(current, titles, **kwargs)), expected)

    def test_release_bumps(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4")
        self.check("1.2.3", ["fix: a", "feat: b"], "1.3.0")
        self.check("1.2.3", ["feat!: b"], "2.0.0")
        self.check("0.0.0", ["fix: a"], "0.0.1")
        self.check("0.9.9", ["feat(x)!: b"], "1.0.0")

    def test_no_release(self) -> None:
        self.check("1.2.3", [], "1.2.3")
        self.check("1.2.3", ["docs: a", "chore: b"], "1.2.3")
        self.check("1.2.3-rc.1", ["docs: a"], "1.2.3-rc.1", prerelease="rc")
        current = Version(1, 2, 3)
        self.assertIs(next_version(current, []), current)

    def test_build_metadata_dropped(self) -> None:
        self.check("1.2.3+sha.abc", ["fix: a"], "1.2.4")

    def test_finalize_prerelease(self) -> None:
        self.check("1.2.0-rc.1", ["fix: a"], "1.2.0")
        self.check("1.2.0-rc.1", ["feat: a"], "1.2.0")
        self.check("1.2.0-rc.1", ["feat!: a"], "2.0.0")
        self.check("2.0.0-rc.1", ["feat!: a"], "2.0.0")
        self.check("1.2.1-rc.1", ["feat: a"], "1.3.0")

    def test_start_prerelease(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4-rc.1", prerelease="rc")
        self.check("1.2.3", ["feat: a"], "1.3.0-beta.1", prerelease="beta")
        self.check("1.2.3", ["feat!: a"], "2.0.0-alpha.next.1", prerelease="alpha.next")

    def test_continue_prerelease(self) -> None:
        self.check("1.3.0-rc.1", ["fix: a"], "1.3.0-rc.2", prerelease="rc")
        self.check("1.3.0-rc.9", ["feat: a"], "1.3.0-rc.10", prerelease="rc")
        self.check("1.3.0-alpha.4", ["fix: a"], "1.3.0-beta.1", prerelease="beta")
        self.check("1.3.0-rc", ["fix: a"], "1.3.0-rc.1", prerelease="rc")
        self.check("1.3.0-rc.1", ["feat!: a"], "2.0.0-rc.1", prerelease="rc")

    def test_prerelease_must_advance(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-beta.2", ["fix: a"], prerelease="alpha")
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.x", ["fix: a"], prerelease="rc")

    def test_invalid_prerelease_label(self) -> None:
        for label in ["", "rc.", ".rc", "rc..1", "01", "r c", "rc\n", "rc+1", "ü"]:
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], prerelease=label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]

    def test_invalid_label_rejected_even_without_release(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", [], prerelease="")

    def test_invalid_current(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("v1.0.0", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version((1, 0, 0), ["fix: a"])  # type: ignore[arg-type]

    def test_malformed_title(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "bogus"])

    def test_deterministic(self) -> None:
        titles = ["fix: a", "feat(ui): b", "docs: c"]
        first = next_version("1.4.2", titles, prerelease="rc")
        self.assertEqual(first, next_version("1.4.2", list(reversed(titles)), prerelease="rc"))
        self.assertEqual(first, parse_version("1.5.0-rc.1"))


if __name__ == "__main__":
    unittest.main()
