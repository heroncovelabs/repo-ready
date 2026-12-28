import dataclasses
import itertools
import unittest

from repo_ready.d28f_semver_bump_054 import (
    BumpLevel,
    BumpResult,
    CommitTitle,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
)


def bumped(current: str, titles: list[str], **kwargs: str) -> str:
    return str(next_version(current, titles, **kwargs).next)


class TestVersionParse(unittest.TestCase):
    def test_round_trip(self) -> None:
        for text in ("0.0.0", "1.2.3", "10.20.30", "1.0.0-alpha.1", "1.0.0-0.3.7+exp.sha.5114f85"):
            self.assertEqual(str(Version.parse(text)), text)

    def test_fields(self) -> None:
        version = Version.parse("1.2.3-rc.1+build.007")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "007")))
        self.assertTrue(version.is_prerelease)
        self.assertEqual(version.release, Version(1, 2, 3))

    def test_large_numbers(self) -> None:
        self.assertEqual(Version.parse("999999999999.0.1").major, 999999999999)

    def test_rejects_malformed(self) -> None:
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
            "-1.2.3",
            "1.2.3-",
            "1.2.3-rc..1",
            "1.2.3-rc.01",
            "1.2.3+",
            "1.2.3+b_1",
            "1.2.3-ünicode",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Version.parse(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            Version.parse(123)  # type: ignore[arg-type]

    def test_constructor_validation(self) -> None:
        with self.assertRaises(ValueError):
            Version(-1, 0, 0)
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Version(1, 0, 0, ("",))
        with self.assertRaises(ValueError):
            Version(1, 0, 0, ("01",))
        self.assertEqual(Version(1, 0, 0, (), ("01",)).build, ("01",))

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
        shuffled = sorted(ordered, key=lambda text: text[::-1])
        result = sorted((Version.parse(t) for t in shuffled), key=Version.precedence_key)
        self.assertEqual([str(v) for v in result], ordered)

    def test_precedence_ignores_build(self) -> None:
        self.assertEqual(
            Version.parse("1.0.0+a").precedence_key(),
            Version.parse("1.0.0+b").precedence_key(),
        )


class TestParseCommitTitle(unittest.TestCase):
    def test_simple(self) -> None:
        self.assertEqual(
            parse_commit_title("feat: add parser"),
            CommitTitle("feat", None, False, "add parser"),
        )

    def test_scope_and_breaking(self) -> None:
        commit = parse_commit_title("refactor(core api)!: drop legacy flag")
        self.assertEqual(commit, CommitTitle("refactor", "core api", True, "drop legacy flag"))
        self.assertIs(commit.level, BumpLevel.MAJOR)

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit_title("FIX: typo").type, "fix")

    def test_levels(self) -> None:
        cases = {
            "feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "perf: x": BumpLevel.PATCH,
            "docs: x": BumpLevel.NONE,
            "chore(deps): x": BumpLevel.NONE,
            "docs!: x": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).level, level)

    def test_rejects_malformed(self) -> None:
        for title in (
            "",
            "add parser",
            "feat:add parser",
            "feat: ",
            "feat:  leading space",
            "feat: trailing space ",
            "feat: two\nlines",
            "feat: x\n",
            " feat: x",
            "feat(): x",
            "feat( core): x",
            "feat(a(b)): x",
            "feat !: x",
            "1feat: x",
            "Merge branch 'main'",
        ):
            with self.subTest(title=title), self.assertRaises(ValueError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertIs(bump_level([]), BumpLevel.NONE)

    def test_highest_wins(self) -> None:
        commits = [parse_commit_title(t) for t in ("fix: a", "feat: b", "docs: c")]
        self.assertIs(bump_level(commits), BumpLevel.MINOR)


class TestNextVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(bumped("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bumped("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(bumped("1.2.3", ["feat: b", "fix(x)!: c"]), "2.0.0")
        self.assertEqual(bumped("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bumped("0.9.9", ["feat!: a"]), "1.0.0")

    def test_result_fields(self) -> None:
        result = next_version(Version(1, 0, 0), ["feat: a", "docs: b"])
        self.assertEqual(
            result,
            BumpResult(
                Version(1, 0, 0),
                Version(1, 1, 0),
                BumpLevel.MINOR,
                (CommitTitle("feat", None, False, "a"), CommitTitle("docs", None, False, "b")),
            ),
        )
        self.assertTrue(result.changed)

    def test_no_releasable_commits(self) -> None:
        for titles in ([], ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                result = next_version("1.2.3-rc.1", titles, prerelease="rc")
                self.assertEqual(result.next, Version.parse("1.2.3-rc.1"))
                self.assertIs(result.level, BumpLevel.NONE)
                self.assertFalse(result.changed)

    def test_accepts_generator(self) -> None:
        self.assertEqual(str(next_version("1.0.0", (t for t in ["fix: a"])).next), "1.0.1")

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(bumped("1.2.3+build.5", ["fix: a"]), "1.2.4")

    def test_order_independent(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c", "perf: d"]
        results = {bumped("1.2.3", list(p)) for p in itertools.permutations(titles)}
        self.assertEqual(results, {"1.3.0"})

    def test_deterministic(self) -> None:
        titles = ["fix: a", "feat(x): b"]
        self.assertEqual(next_version("1.0.0", titles), next_version("1.0.0", titles))

    def test_prerelease_graduates(self) -> None:
        self.assertEqual(bumped("1.2.0-rc.2", ["fix: a"]), "1.2.0")
        self.assertEqual(bumped("1.2.0-rc.2", ["feat: a"]), "1.2.0")
        self.assertEqual(bumped("1.2.1-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(bumped("2.0.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(bumped("1.1.0-rc.1", ["feat!: a"]), "2.0.0")

    def test_start_prerelease_line(self) -> None:
        self.assertEqual(bumped("1.2.3", ["feat: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(bumped("1.2.3", ["fix!: a"], prerelease="beta"), "2.0.0-beta.1")
        self.assertEqual(bumped("1.2.0-alpha.3", ["fix: a"], prerelease="beta"), "1.2.0-beta.1")

    def test_continue_prerelease_line(self) -> None:
        self.assertEqual(bumped("1.3.0-rc.1", ["fix: a"], prerelease="rc"), "1.3.0-rc.2")
        self.assertEqual(bumped("1.3.0-rc.9", ["feat: a"], prerelease="rc"), "1.3.0-rc.10")
        self.assertEqual(bumped("1.3.0-rc", ["fix: a"], prerelease="rc"), "1.3.0-rc.1")

    def test_prerelease_escalates_to_major(self) -> None:
        self.assertEqual(bumped("1.3.0-rc.4", ["feat!: a"], prerelease="rc"), "2.0.0-rc.1")

    def test_rejects_lower_precedence_result(self) -> None:
        with self.assertRaisesRegex(ValueError, "would not be greater"):
            next_version("1.3.0-rc.1", ["fix: a"], prerelease="beta")

    def test_invalid_current(self) -> None:
        with self.assertRaises(ValueError):
            next_version("v1.0.0", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version((1, 0, 0), ["fix: a"])  # type: ignore[arg-type]

    def test_invalid_prerelease_label(self) -> None:
        for label in ("", "1", "r.c", "rc_1", "rc "):
            with self.subTest(label=label), self.assertRaises(ValueError):
                next_version("1.0.0", ["fix: a"], prerelease=label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]

    def test_malformed_title_reports_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^commit 1: not a conventional commit title"):
            next_version("1.0.0", ["fix: a", "oops", "feat: b"])
        with self.assertRaisesRegex(TypeError, r"^commit 0: "):
            next_version("1.0.0", [None])  # type: ignore[list-item]

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
