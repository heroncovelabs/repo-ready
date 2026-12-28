import dataclasses
import unittest

from repo_ready.d28f_semver_bump_194 import (
    BumpLevel,
    BumpResult,
    CommitInfo,
    SemverBumpError,
    Version,
    classify_commit,
    next_version,
)


def bump(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(next_version(current, titles, prerelease).next)


class TestVersion(unittest.TestCase):
    def test_parse_full_version(self) -> None:
        version = Version.parse("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")
        self.assertTrue(version.is_prerelease)
        self.assertEqual(version.release(), Version(1, 2, 3))

    def test_parse_boundaries(self) -> None:
        self.assertEqual(Version.parse("0.0.0"), Version(0, 0, 0))
        big = 2**64
        self.assertEqual(Version.parse(f"{big}.0.{big}"), Version(big, 0, big))
        self.assertEqual(Version.parse("1.0.0-0").prerelease, ("0",))
        self.assertEqual(Version.parse("1.0.0-0a.--x").prerelease, ("0a", "--x"))
        self.assertEqual(Version.parse("1.0.0+001").build, ("001",))

    def test_parse_rejects_malformed(self) -> None:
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
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3+",
            "1.2.3+a..b",
            "1.2.3-ré",
            "a.b.c",
        ]:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                Version.parse(text)

    def test_parse_rejects_non_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version.parse(123)  # type: ignore[arg-type]

    def test_constructor_validation(self) -> None:
        for args in [
            (-1, 0, 0),
            (0, True, 0),
            (0, 0, 1.0),
            (1, 0, 0, ["rc"]),
            (1, 0, 0, ("01",)),
            (1, 0, 0, ("",)),
            (1, 0, 0, (), ("a b",)),
        ]:
            with self.subTest(args=args), self.assertRaises(SemverBumpError):
                Version(*args)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SemverBumpError, ValueError))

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
        shuffled = [Version.parse(v) for v in reversed(ordered)]
        self.assertEqual([str(v) for v in sorted(shuffled)], ordered)

    def test_build_metadata_ignored_for_precedence(self) -> None:
        a, b = Version.parse("1.0.0+a"), Version.parse("1.0.0+b")
        self.assertFalse(a < b)
        self.assertFalse(b < a)


class TestClassifyCommit(unittest.TestCase):
    def test_parses_fields(self) -> None:
        self.assertEqual(
            classify_commit("feat(api): add endpoint"),
            CommitInfo("feat", "api", False, "add endpoint"),
        )
        self.assertEqual(
            classify_commit("refactor!: drop py3.10"),
            CommitInfo("refactor", None, True, "drop py3.10"),
        )

    def test_levels(self) -> None:
        cases = {
            "feat: x": BumpLevel.MINOR,
            "Feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "perf(db): x": BumpLevel.PATCH,
            "docs: x": BumpLevel.NONE,
            "chore(deps): x": BumpLevel.NONE,
            "ci-config: x": BumpLevel.NONE,
            "fix!: x": BumpLevel.MAJOR,
            "docs(readme)!: x": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(classify_commit(title).level, level)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(classify_commit("FIX: x").type, "fix")

    def test_rejects_malformed_titles(self) -> None:
        for title in [
            "",
            "   ",
            "add feature",
            "feat add feature",
            "feat:add feature",
            "feat:  ",
            "feat: ",
            "feat(): x",
            "feat( api): x",
            "feat(a)(b): x",
            "feat !: x",
            "feat!!: x",
            "1feat: x",
            " feat: x",
            "feat: x ",
            "feat: x\n",
            "feat: x\nbody",
            "Merge branch 'main'",
        ]:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                classify_commit(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            classify_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bump("0.9.9", ["chore!: a"]), "1.0.0")

    def test_highest_level_wins_regardless_of_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat(x): c", "perf: d"]
        self.assertEqual(bump("1.0.0", titles), "1.1.0")
        self.assertEqual(bump("1.0.0", list(reversed(titles))), "1.1.0")
        self.assertEqual(bump("1.0.0", titles + ["fix(core)!: e"]), "2.0.0")

    def test_result_fields(self) -> None:
        result = next_version("1.2.3+meta", ["fix!: a", "feat: b", "refactor(x)!: c"])
        self.assertEqual(
            result,
            BumpResult(
                Version(1, 2, 3, (), ("meta",)),
                Version(2, 0, 0),
                BumpLevel.MAJOR,
                ("fix!: a", "refactor(x)!: c"),
            ),
        )
        self.assertTrue(result.changed)

    def test_accepts_version_instance_and_tuple(self) -> None:
        result = next_version(Version(1, 0, 0), ("fix: a",))
        self.assertEqual(result.next, Version(1, 0, 1))

    def test_no_releasable_commits_keeps_version(self) -> None:
        for titles in ([], ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                result = next_version("1.2.3-rc.1", titles, prerelease="rc")
                self.assertIs(result.level, BumpLevel.NONE)
                self.assertEqual(result.next, result.current)
                self.assertFalse(result.changed)
                self.assertEqual(result.breaking, ())

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(bump("1.2.3+abc", ["fix: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3-rc.1+abc", ["fix: a"]), "1.2.3")

    def test_prerelease_finalization(self) -> None:
        cases = [
            ("1.2.3-rc.1", "fix: a", "1.2.3"),
            ("1.2.3-rc.1", "feat: a", "1.3.0"),
            ("1.2.0-rc.1", "feat: a", "1.2.0"),
            ("1.2.0-rc.1", "fix: a", "1.2.0"),
            ("1.2.0-rc.1", "feat!: a", "2.0.0"),
            ("2.0.0-rc.1", "feat!: a", "2.0.0"),
            ("2.0.0-alpha", "fix: a", "2.0.0"),
        ]
        for current, title, expected in cases:
            with self.subTest(current=current, title=title):
                self.assertEqual(bump(current, [title]), expected)

    def test_start_prerelease(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"], "rc"), "1.2.4-rc.1")
        self.assertEqual(bump("1.2.3", ["feat: a"], "beta"), "1.3.0-beta.1")
        self.assertEqual(bump("1.2.3", ["feat!: a"], "alpha.pre"), "2.0.0-alpha.pre.1")

    def test_continue_prerelease_counter(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")
        self.assertEqual(bump("2.0.0-rc.0", ["feat!: a"], "rc"), "2.0.0-rc.1")

    def test_prerelease_restarts_on_new_line_or_label(self) -> None:
        self.assertEqual(bump("1.3.0-rc.4", ["feat!: a"], "rc"), "2.0.0-rc.1")
        self.assertEqual(bump("1.3.1-rc.4", ["feat: a"], "rc"), "1.4.0-rc.1")
        self.assertEqual(bump("1.3.0-alpha.4", ["fix: a"], "beta"), "1.3.0-beta.1")
        self.assertEqual(bump("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_prerelease_must_sort_above_current(self) -> None:
        for current, label in [("1.3.0-rc.1", "beta"), ("1.3.0-rc.x", "rc")]:
            with self.subTest(current=current, label=label):
                with self.assertRaisesRegex(SemverBumpError, "would not sort above"):
                    next_version(current, ["fix: a"], prerelease=label)

    def test_large_numbers(self) -> None:
        big = 2**63 - 1
        self.assertEqual(bump(f"{big}.{big}.{big}", ["fix: a"]), f"{big}.{big}.{big + 1}")
        self.assertEqual(bump(f"1.0.0-rc.{big}", ["fix: a"], "rc"), f"1.0.0-rc.{big + 1}")

    def test_invalid_inputs(self) -> None:
        cases = [
            ("1.2", ["fix: a"], None),
            ("1.2.3", "fix: a", None),
            ("1.2.3", b"fix: a", None),
            ("1.2.3", {"fix: a"}, None),
            ("1.2.3", None, None),
            ("1.2.3", ["fix: a", "oops"], None),
            ("1.2.3", ["fix: a", 7], None),
            ("1.2.3", ["fix: a"], ""),
            ("1.2.3", ["fix: a"], "rc..1"),
            ("1.2.3", ["fix: a"], "r c"),
            ("1.2.3", ["fix: a"], "01"),
            ("1.2.3", ["fix: a"], 1),
        ]
        for current, titles, pre in cases:
            with self.subTest(current=current, titles=titles, pre=pre):
                with self.assertRaises(SemverBumpError):
                    next_version(current, titles, pre)  # type: ignore[arg-type]

    def test_malformed_title_error_names_title(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, "'oops'"):
            next_version("1.0.0", ["feat: a", "oops"])

    def test_deterministic(self) -> None:
        titles = ["fix: a", "feat: b", "docs!: c"]
        first = next_version("0.4.1-beta.2", titles, "beta")
        self.assertEqual(first, next_version("0.4.1-beta.2", titles, "beta"))
        self.assertEqual(str(first.next), "1.0.0-beta.1")


if __name__ == "__main__":
    unittest.main()
