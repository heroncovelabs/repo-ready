import unittest

from repo_ready.d28f_semver_bump_124 import (
    Bump,
    SemverBumpError,
    Version,
    classify_commit,
    next_version,
    parse_version,
    required_bump,
    sort_versions,
)


class TestParseVersion(unittest.TestCase):
    def test_round_trips_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = 2**64
        self.assertEqual(parse_version(f"{big}.0.0").major, big)
        self.assertEqual(parse_version("1.0.0-0").prerelease, ("0",))
        self.assertEqual(parse_version("1.0.0-0a.-x").prerelease, ("0a", "-x"))
        self.assertEqual(parse_version("1.0.0+001").build, ("001",))

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            " 1.2.3",
            "1.2.3\n",
            "01.2.3",
            "1.02.3",
            "1.2.3-",
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3+",
            "1.2.3+a_b",
            "a.b.c",
            None,
            123,
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)


class TestVersion(unittest.TestCase):
    def test_rejects_invalid_fields(self) -> None:
        bad = [
            (-1, 0, 0),
            (True, 0, 0),
            (1.0, 0, 0),
            (1, 0, 0, ["rc"]),
            (1, 0, 0, ("01",)),
            (1, 0, 0, ("",)),
            (1, 0, 0, (), ("a+b",)),
            (1, 0, 0, (), (5,)),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(SemverBumpError):
                Version(*args)

    def test_precedence_follows_spec_example(self) -> None:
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
        shuffled = [parse_version(text) for text in reversed(ordered)]
        self.assertEqual([str(v) for v in sort_versions(shuffled)], ordered)

    def test_sort_is_deterministic_for_build_metadata(self) -> None:
        versions = [parse_version("1.0.0+b"), parse_version("1.0.0+a"), parse_version("1.0.0")]
        self.assertEqual([str(v) for v in sort_versions(versions)], ["1.0.0", "1.0.0+a", "1.0.0+b"])
        self.assertEqual(sort_versions(versions), sort_versions(reversed(versions)))

    def test_sort_empty_and_invalid(self) -> None:
        self.assertEqual(sort_versions([]), [])
        with self.assertRaises(SemverBumpError):
            sort_versions(["1.0.0"])


class TestClassifyCommit(unittest.TestCase):
    def test_bump_levels(self) -> None:
        cases = {
            "feat: add exporter": Bump.MINOR,
            "feat(cli): add flag": Bump.MINOR,
            "FEAT: shouting": Bump.MINOR,
            "fix: handle empty input": Bump.PATCH,
            "perf(core): faster": Bump.PATCH,
            "docs: typo": Bump.NONE,
            "chore(deps): bump": Bump.NONE,
            "feat!: drop python 3.8": Bump.MAJOR,
            "refactor(api)!: rename": Bump.MAJOR,
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertIs(classify_commit(title), expected)

    def test_rejects_malformed_titles(self) -> None:
        bad = [
            "",
            "add exporter",
            "feat add exporter",
            "feat:add exporter",
            "feat: ",
            "feat:  ",
            " feat: leading space",
            "feat(): empty scope",
            "feat(a)(b): two scopes",
            "feat!!: double bang",
            "feat: line one\nline two",
            "fix: trailing newline\n",
            "Merge branch 'main'",
            None,
            b"feat: bytes",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                classify_commit(title)


class TestRequiredBump(unittest.TestCase):
    def test_strongest_bump_wins(self) -> None:
        self.assertIs(required_bump(["docs: a", "fix: b", "feat: c"]), Bump.MINOR)
        self.assertIs(required_bump(["fix: b", "feat!: c", "feat: d"]), Bump.MAJOR)
        self.assertIs(required_bump(iter(["fix: b"])), Bump.PATCH)

    def test_empty_input(self) -> None:
        self.assertIs(required_bump([]), Bump.NONE)
        self.assertIs(required_bump(["docs: only docs"]), Bump.NONE)

    def test_rejects_single_string_and_bad_records(self) -> None:
        for titles in ("feat: x", b"feat: x", ["fix: ok", "oops"], ["fix: ok", None]):
            with self.subTest(titles=titles), self.assertRaises(SemverBumpError):
                required_bump(titles)


class TestNextVersion(unittest.TestCase):
    def bump(self, current: str, titles: list[str], prerelease: str | None = None) -> str:
        return str(next_version(current, titles, prerelease=prerelease))

    def test_release_bumps(self) -> None:
        self.assertEqual(self.bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(self.bump("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(self.bump("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(self.bump("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(self.bump("0.9.9", ["feat: a"]), "0.10.0")

    def test_accepts_version_objects(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0), ["fix: a"]), Version(1, 0, 1))

    def test_no_releasable_commits_returns_current(self) -> None:
        current = parse_version("1.2.3-rc.1+meta")
        self.assertIs(next_version(current, []), current)
        self.assertIs(next_version(current, ["docs: a", "chore: b"], prerelease="rc"), current)

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(self.bump("1.2.3+build.7", ["fix: a"]), "1.2.4")

    def test_prerelease_finalizes_its_release_line(self) -> None:
        self.assertEqual(self.bump("1.2.0-rc.1", ["fix: a"]), "1.2.0")
        self.assertEqual(self.bump("1.2.0-rc.1", ["feat: a"]), "1.2.0")
        self.assertEqual(self.bump("1.2.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(self.bump("1.2.3-rc.1", ["fix: a"]), "1.2.3")
        self.assertEqual(self.bump("1.2.3-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(self.bump("2.0.0-beta", ["feat!: a"]), "2.0.0")

    def test_prerelease_label(self) -> None:
        self.assertEqual(self.bump("1.2.3", ["fix: a"], "rc"), "1.2.4-rc.1")
        self.assertEqual(self.bump("1.2.3", ["feat!: a"], "alpha"), "2.0.0-alpha.1")
        self.assertEqual(self.bump("2.0.0-rc.1", ["fix: a"], "rc"), "2.0.0-rc.2")
        self.assertEqual(self.bump("2.0.0-rc.9", ["feat!: a"], "rc"), "2.0.0-rc.10")
        self.assertEqual(self.bump("2.0.0-beta.3", ["fix: a"], "rc"), "2.0.0-rc.1")
        self.assertEqual(self.bump("2.0.0-rc", ["fix: a"], "rc"), "2.0.0-rc.1")
        self.assertEqual(self.bump("1.2.0-rc.4", ["feat!: a"], "rc"), "2.0.0-rc.1")

    def test_rejects_prerelease_that_would_go_backwards(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("2.0.0-rc.1", ["fix: a"], prerelease="beta")

    def test_rejects_invalid_arguments(self) -> None:
        cases = [
            ("v1.2.3", ["fix: a"], None),
            (None, ["fix: a"], None),
            ((1, 2, 3), ["fix: a"], None),
            ("1.2.3", "fix: a", None),
            ("1.2.3", ["not conventional"], None),
            ("1.2.3", ["fix: a"], ""),
            ("1.2.3", ["fix: a"], "1"),
            ("1.2.3", ["fix: a"], "rc.1"),
            ("1.2.3", ["fix: a"], "r_c"),
            ("1.2.3", ["fix: a"], "rc\n"),
            ("1.2.3", ["fix: a"], 1),
        ]
        for current, titles, label in cases:
            with self.subTest(current=current, titles=titles, label=label), self.assertRaises(SemverBumpError):
                next_version(current, titles, prerelease=label)


if __name__ == "__main__":
    unittest.main()
