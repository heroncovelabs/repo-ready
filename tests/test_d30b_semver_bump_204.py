import unittest

from repo_ready.d30b_semver_bump_204 import (
    Bump,
    BumpResult,
    Commit,
    SemverBumpError,
    Version,
    next_version,
    parse_commit,
)


def bumped(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(next_version(current, titles, prerelease).next)


class TestVersionParse(unittest.TestCase):
    def test_parses_core_prerelease_and_build(self) -> None:
        version = Version.parse("1.2.3-rc.1+build.7")
        self.assertEqual(version.core, (1, 2, 3))
        self.assertEqual(version.prerelease, ("rc", "1"))
        self.assertEqual(version.build, ("build", "7"))
        self.assertTrue(version.is_prerelease)
        self.assertEqual(str(version), "1.2.3-rc.1+build.7")

    def test_round_trips(self) -> None:
        for text in ("0.0.0", "10.20.30", "1.0.0-alpha", "1.0.0-0.3.7", "1.0.0-x-y.7z.92", "1.0.0+001", "1.0.0-a+b-c"):
            with self.subTest(text=text):
                self.assertEqual(str(Version.parse(text)), text)

    def test_large_numbers(self) -> None:
        big = "99999999999999999999"
        self.assertEqual(Version.parse(f"{big}.0.0").major, int(big))

    def test_rejects_malformed_versions(self) -> None:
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
            "1.2.3+b..1",
            "1.2.3-r_c",
            "1.2.3-é",
            "١.2.3",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                Version.parse(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", ["1.2.3"]):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                Version.parse(value)

    def test_constructor_validates_fields(self) -> None:
        bad = [
            (-1, 0, 0),
            (1, True, 0),
            (1.0, 0, 0),
            (1, 0, "0"),
            (1, 0, 0, ("01",)),
            (1, 0, 0, ("",)),
            (1, 0, 0, ["rc"]),
            (1, 0, 0, (), ("a b",)),
            (1, 0, 0, (), (1,)),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(SemverBumpError):
                Version(*args)


class TestVersionOrdering(unittest.TestCase):
    def test_spec_precedence_example(self) -> None:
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
        self.assertEqual([str(v) for v in sorted(reversed(versions))], ordered)
        for low, high in zip(versions, versions[1:]):
            self.assertLess(low, high)

    def test_build_metadata_is_ignored(self) -> None:
        self.assertEqual(Version.parse("1.0.0+a"), Version.parse("1.0.0+b"))
        self.assertEqual(hash(Version.parse("1.0.0+a")), hash(Version.parse("1.0.0")))

    def test_compare_with_other_type(self) -> None:
        self.assertNotEqual(Version.parse("1.0.0"), "1.0.0")
        with self.assertRaises(TypeError):
            Version.parse("1.0.0") < "1.0.0"


class TestParseCommit(unittest.TestCase):
    def test_parses_parts(self) -> None:
        self.assertEqual(parse_commit("feat(api)!: drop v1"), Commit("feat", "api", True, "drop v1"))
        self.assertEqual(parse_commit("fix: handle empty rows"), Commit("fix", None, False, "handle empty rows"))
        self.assertEqual(parse_commit("chore(deps/dev-1.x): bump"), Commit("chore", "deps/dev-1.x", False, "bump"))

    def test_bump_levels(self) -> None:
        cases = {
            "feat: x": Bump.MINOR,
            "fix: x": Bump.PATCH,
            "perf: x": Bump.PATCH,
            "docs: x": Bump.NONE,
            "chore!: x": Bump.MAJOR,
            "fix(core)!: x": Bump.MAJOR,
        }
        for title, bump in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit(title).bump, bump)

    def test_rejects_malformed_titles(self) -> None:
        bad = [
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:x",
            "feat:  x",
            "feat: x ",
            "feat: x\n",
            "feat: x\nmore",
            "feat: a" + chr(0x2028) + "b",
            "feat: a\tb",
            "Feat: x",
            "FEAT: x",
            "feature: x",
            "wip: x",
            "feat(): x",
            "feat(API): x",
            "feat(a b): x",
            "feat(api: x",
            "feat!!: x",
            "feat!(api): x",
            " feat: x",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit(title)

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"feat: x"):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_commit(value)


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(bumped("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bumped("1.2.3", ["perf: a", "docs: b"]), "1.2.4")
        self.assertEqual(bumped("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(bumped("1.2.3", ["feat: a", "refactor!: b"]), "2.0.0")
        self.assertEqual(bumped("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bumped("0.9.9", ["feat!: a"]), "1.0.0")

    def test_result_fields(self) -> None:
        result = next_version(Version.parse("1.0.0"), ["docs: a", "feat(cli): b"])
        self.assertIsInstance(result, BumpResult)
        self.assertEqual(result.current, Version.parse("1.0.0"))
        self.assertEqual(result.next, Version.parse("1.1.0"))
        self.assertIs(result.bump, Bump.MINOR)
        self.assertEqual([c.type for c in result.commits], ["docs", "feat"])

    def test_empty_and_non_releasing_inputs(self) -> None:
        for titles in ([], (), iter([]), ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                result = next_version("1.2.3-rc.1", titles)
                self.assertIs(result.bump, Bump.NONE)
                self.assertEqual(str(result.next), "1.2.3-rc.1")

    def test_order_independent(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c", "perf!: d"]
        results = {bumped("3.4.5", order) for order in (titles, titles[::-1], sorted(titles))}
        self.assertEqual(results, {"4.0.0"})

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(bumped("1.2.3+sha.abc", ["fix: a"]), "1.2.4")
        self.assertEqual(bumped("1.2.3+sha.abc", ["fix: a"], "rc"), "1.2.4-rc.0")

    def test_huge_numbers(self) -> None:
        big = 10**30
        self.assertEqual(bumped(f"1.2.{big}", ["fix: a"]), f"1.2.{big + 1}")


class TestPrereleaseHandling(unittest.TestCase):
    def test_start_prerelease_from_stable(self) -> None:
        self.assertEqual(bumped("1.2.3", ["fix: a"], "rc"), "1.2.4-rc.0")
        self.assertEqual(bumped("1.2.3", ["feat: a"], "beta"), "1.3.0-beta.0")
        self.assertEqual(bumped("1.2.3", ["feat!: a"], "alpha"), "2.0.0-alpha.0")

    def test_increment_counter_when_core_covers_bump(self) -> None:
        self.assertEqual(bumped("2.0.0-rc.1", ["feat!: a"], "rc"), "2.0.0-rc.2")
        self.assertEqual(bumped("2.0.0-rc.1", ["fix: a"], "rc"), "2.0.0-rc.2")
        self.assertEqual(bumped("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")

    def test_core_bumped_when_not_covered(self) -> None:
        self.assertEqual(bumped("1.3.0-rc.1", ["feat!: a"], "rc"), "2.0.0-rc.0")
        self.assertEqual(bumped("1.2.4-rc.1", ["feat: a"], "rc"), "1.3.0-rc.0")
        self.assertEqual(bumped("1.2.4-rc.1", ["feat: a"]), "1.3.0")

    def test_graduate_prerelease(self) -> None:
        self.assertEqual(bumped("2.0.0-rc.3", ["fix: a"]), "2.0.0")
        self.assertEqual(bumped("2.0.0-rc.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(bumped("1.3.0-beta", ["feat: a"]), "1.3.0")

    def test_switch_label_forward(self) -> None:
        self.assertEqual(bumped("2.0.0-alpha.4", ["fix: a"], "beta"), "2.0.0-beta.0")
        self.assertEqual(bumped("2.0.0-rc", ["fix: a"], "rc"), "2.0.0-rc.0")

    def test_rejects_non_increasing_result(self) -> None:
        for current, label in (("2.0.0-rc.1", "beta"), ("2.0.0-rc.beta.1", "rc")):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                next_version(current, ["fix: a"], label)

    def test_rejects_bad_labels(self) -> None:
        for label in ("", "1", "rc.1", "r c", "rc\n", "rc_1", "é", 1):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], label)


class TestNextVersionInvalidInputs(unittest.TestCase):
    def test_rejects_bad_current(self) -> None:
        for current in ("1.0", "v1.0.0", "", None, 1):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                next_version(current, ["fix: a"])

    def test_rejects_non_iterable_or_single_string_titles(self) -> None:
        for titles in ("fix: a", b"fix: a", None, 5):
            with self.subTest(titles=titles), self.assertRaises(SemverBumpError):
                next_version("1.0.0", titles)

    def test_rejects_malformed_record_anywhere(self) -> None:
        for titles in (["bogus", "feat: a"], ["feat: a", "bogus"], ["fix: a", None], [""]):
            with self.subTest(titles=titles), self.assertRaises(SemverBumpError):
                next_version("1.0.0", titles)


if __name__ == "__main__":
    unittest.main()
