import unittest

from repo_ready.d30b_semver_bump_124 import (
    BumpLevel,
    Commit,
    SemVerError,
    Version,
    bump_level,
    next_version,
    parse_commit,
    sort_versions,
)


class TestVersionParse(unittest.TestCase):
    def test_round_trips_full_grammar(self) -> None:
        for text in ("0.0.0", "1.2.3", "10.20.30", "1.0.0-alpha", "1.0.0-0.3.7", "1.0.0-x-y.7z.92+exp.sha.5114f85"):
            with self.subTest(text=text):
                self.assertEqual(str(Version.parse(text)), text)

    def test_fields(self) -> None:
        version = Version.parse("1.2.3-rc.1+build.007")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "007")))
        self.assertTrue(version.is_prerelease)
        self.assertEqual(version.core, Version(1, 2, 3))

    def test_large_numbers(self) -> None:
        big = "99999999999999999999"
        self.assertEqual(Version.parse(f"{big}.0.0").major, int(big))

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
            "1.2.3-01",
            "1.2.3-",
            "1.2.3+",
            "1.2.3-rc..1",
            "1.2.3-rc.",
            "1.2.3+a..b",
            "1.2.3-r_c",
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "-1.2.3",
            "1.2.3-é",
            "１.2.3",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemVerError):
                Version.parse(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3"):
            with self.subTest(value=value), self.assertRaises(SemVerError):
                Version.parse(value)

    def test_constructor_validates(self) -> None:
        bad = [
            (-1, 0, 0),
            (True, 0, 0),
            (1.0, 0, 0),
            ("1", 0, 0),
            (1, 0, 0, ("01",)),
            (1, 0, 0, ("",)),
            (1, 0, 0, ["rc"]),
            (1, 0, 0, (), ("a+b",)),
            (1, 0, 0, (), (3,)),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(SemVerError):
                Version(*args)


class TestPrecedence(unittest.TestCase):
    def test_spec_example_order(self) -> None:
        ordered = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
            "2.0.0",
            "2.1.0",
            "2.1.1",
        ]
        shuffled = [ordered[i] for i in (5, 0, 10, 7, 3, 9, 1, 6, 8, 2, 4)]
        self.assertEqual([str(v) for v in sort_versions(shuffled)], ordered)

    def test_build_is_deterministic_tie_break(self) -> None:
        result = sort_versions(["1.0.0+b", "1.0.0", "1.0.0+a", Version.parse("0.9.0")])
        self.assertEqual([str(v) for v in result], ["0.9.0", "1.0.0", "1.0.0+a", "1.0.0+b"])
        self.assertEqual(Version.parse("1.0.0+a").precedence_key(), Version.parse("1.0.0+b").precedence_key())

    def test_empty_and_invalid(self) -> None:
        self.assertEqual(sort_versions([]), [])
        with self.assertRaises(SemVerError):
            sort_versions(["1.0.0", "1.0"])
        for value in ("1.0.0", None, 5, [5]):
            with self.subTest(value=value), self.assertRaises(SemVerError):
                sort_versions(value)


class TestParseCommit(unittest.TestCase):
    def test_happy_paths(self) -> None:
        self.assertEqual(parse_commit("feat: add export"), Commit("feat", None, False, "add export"))
        self.assertEqual(parse_commit("fix(cli/args): handle -x"), Commit("fix", "cli/args", False, "handle -x"))
        self.assertEqual(parse_commit("refactor(core)!: drop py3.10"), Commit("refactor", "core", True, "drop py3.10"))
        self.assertEqual(parse_commit("chore!: x").level, BumpLevel.MAJOR)
        self.assertEqual(parse_commit("docs: x").level, BumpLevel.NONE)
        self.assertEqual(parse_commit("perf: x").level, BumpLevel.PATCH)

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "add export",
            "feat add export",
            "feat:add export",
            "feat: ",
            "feat:  leading space",
            "feat: trailing space ",
            "feat: line\n",
            "feat: two\nlines",
            "feat: carriage\rreturn",
            "Feat: upper type",
            "feat(): empty scope",
            "feat(a b): spaced scope",
            "feat(x: open scope",
            "feat!(x): bang before scope",
            "feat!!: double bang",
            "feature: unknown type",
            "wip: unknown type",
            " feat: leading",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemVerError):
                parse_commit(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(SemVerError):
            parse_commit(None)


class TestBumpLevel(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertIs(bump_level([]), BumpLevel.NONE)
        self.assertIs(bump_level(iter(())), BumpLevel.NONE)

    def test_strongest_wins_regardless_of_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c", "chore: d"]
        self.assertIs(bump_level(titles), BumpLevel.MINOR)
        self.assertIs(bump_level(reversed(titles)), BumpLevel.MINOR)
        self.assertIs(bump_level(["fix!: b", "feat: c"]), BumpLevel.MAJOR)
        self.assertIs(bump_level(["ci: a", "test: b"]), BumpLevel.NONE)

    def test_reports_index_of_bad_title(self) -> None:
        with self.assertRaisesRegex(SemVerError, r"titles\[1\]"):
            bump_level(["fix: ok", "nope"])

    def test_rejects_non_iterables(self) -> None:
        for value in ("feat: x", b"feat: x", None, 5):
            with self.subTest(value=value), self.assertRaises(SemVerError):
                bump_level(value)
        with self.assertRaises(SemVerError):
            bump_level(["feat: x", 3])


class TestNextVersion(unittest.TestCase):
    def check(self, current, titles, expected, **kwargs) -> None:
        self.assertEqual(str(next_version(current, titles, **kwargs)), expected)

    def test_stable_bumps(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4")
        self.check("1.2.3", ["perf: a", "docs: b"], "1.2.4")
        self.check("1.2.3", ["fix: a", "feat: b"], "1.3.0")
        self.check("1.2.3", ["feat: a", "fix(x)!: b"], "2.0.0")
        self.check(Version(1, 2, 3), ["fix: a"], "1.2.4")

    def test_no_release_returns_current(self) -> None:
        current = Version.parse("1.2.3-rc.1+meta")
        self.assertIs(next_version(current, []), current)
        self.assertIs(next_version(current, ["docs: a", "ci: b"], prerelease="rc"), current)

    def test_drops_build_metadata(self) -> None:
        self.check("1.2.3+sha.1", ["fix: a"], "1.2.4")

    def test_initial_development(self) -> None:
        self.check("0.0.0", ["fix: a"], "0.0.1")
        self.check("0.3.4", ["feat: a"], "0.4.0")
        self.check("0.3.4", ["feat!: a"], "0.4.0")
        self.check("0.4.0-rc.1", ["feat!: a"], "0.4.0")

    def test_finalizes_reserved_prerelease(self) -> None:
        self.check("1.3.0-rc.2", ["fix: a"], "1.3.0")
        self.check("1.3.0-rc.2", ["feat: a"], "1.3.0")
        self.check("1.3.0-rc.2", ["feat!: a"], "2.0.0")
        self.check("2.0.0-beta", ["feat!: a"], "2.0.0")
        self.check("1.2.4-rc.1", ["fix: a"], "1.2.4")
        self.check("1.2.4-rc.1", ["feat: a"], "1.3.0")

    def test_prerelease_counter(self) -> None:
        self.check("1.2.3", ["feat: a"], "1.3.0-rc.1", prerelease="rc")
        self.check("1.3.0-rc.1", ["fix: a"], "1.3.0-rc.2", prerelease="rc")
        self.check("1.3.0-rc.9", ["feat: a"], "1.3.0-rc.10", prerelease="rc")
        self.check("1.3.0-rc", ["fix: a"], "1.3.0-rc.1", prerelease="rc")
        self.check("1.3.0-alpha.4", ["fix: a"], "1.3.0-beta.1", prerelease="beta")
        self.check("1.3.0-rc.1", ["feat!: a"], "2.0.0-rc.1", prerelease="rc")

    def test_rejects_regressing_prerelease(self) -> None:
        with self.assertRaises(SemVerError):
            next_version("1.3.0-rc.2", ["fix: a"], prerelease="alpha")

    def test_rejects_invalid_arguments(self) -> None:
        for label in ("", "1", "r.c", "rc\n", "r_c", 1, True):
            with self.subTest(label=label), self.assertRaises(SemVerError):
                next_version("1.0.0", ["fix: a"], prerelease=label)
        for current in ("v1.0.0", "1.0", None, 1, (1, 0, 0)):
            with self.subTest(current=current), self.assertRaises(SemVerError):
                next_version(current, ["fix: a"])
        with self.assertRaises(SemVerError):
            next_version("1.0.0", ["fix: a", "bad title"])


if __name__ == "__main__":
    unittest.main()
