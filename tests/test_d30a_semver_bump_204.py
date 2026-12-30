import unittest

from repo_ready.d30a_semver_bump_204 import (
    Bump,
    Commit,
    SemverBumpError,
    Version,
    compare_versions,
    compute_next_version,
    parse_commit_title,
)


def bump(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(compute_next_version(current, titles, prerelease=prerelease).next)


class TestVersion(unittest.TestCase):
    def test_parse_and_format_round_trip(self) -> None:
        for text in ("0.0.0", "1.2.3", "10.20.30", "1.0.0-alpha.1", "1.0.0-0.3.7", "1.0.0-x-y.z+001.sha-5", "1.0.0+build"):
            with self.subTest(text=text):
                self.assertEqual(str(Version.parse(text)), text)

    def test_parse_fields(self) -> None:
        version = Version.parse("1.2.3-rc.1+exp.sha.5114f85")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("exp", "sha", "5114f85")))
        self.assertEqual(version.core, (1, 2, 3))

    def test_large_numbers(self) -> None:
        self.assertEqual(Version.parse("99999999999999999999.0.0").major, 99999999999999999999)

    def test_rejects_malformed_strings(self) -> None:
        bad = [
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
            "1.2.3-a..b",
            "1.2.3-.a",
            "1.2.3-a.",
            "1.2.3+a..b",
            "1.2.3-01",
            "1.2.3-rc.01",
            "1.2.3-ä",
            "1.2.3+b_1",
            "١.2.3",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                Version.parse(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3"):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                Version.parse(value)

    def test_constructor_validation(self) -> None:
        bad = [
            (-1, 0, 0),
            (True, 0, 0),
            (1.0, 0, 0),
            ("1", 0, 0),
            (1, 0, 0, ["rc"]),
            (1, 0, 0, ("",)),
            (1, 0, 0, ("01",)),
            (1, 0, 0, (), ("a b",)),
            (1, 0, 0, (1,)),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(SemverBumpError):
                Version(*args)

    def test_build_leading_zeros_allowed(self) -> None:
        self.assertEqual(Version(1, 0, 0, (), ("007",)).build, ("007",))


class TestCompareVersions(unittest.TestCase):
    def test_spec_precedence_order(self) -> None:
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
        for low, high in zip(ordered, ordered[1:]):
            with self.subTest(low=low, high=high):
                self.assertEqual(compare_versions(low, high), -1)
                self.assertEqual(compare_versions(high, low), 1)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(compare_versions("1.0.0+a", "1.0.0+b"), 0)
        self.assertEqual(compare_versions(Version(1, 0, 0), "1.0.0"), 0)

    def test_numeric_identifiers_compare_numerically(self) -> None:
        self.assertEqual(compare_versions("1.0.0-2", "1.0.0-10"), -1)
        self.assertEqual(compare_versions("1.0.0-10", "1.0.0-a"), -1)

    def test_rejects_invalid(self) -> None:
        with self.assertRaises(SemverBumpError):
            compare_versions("1.0", "1.0.0")


class TestParseCommitTitle(unittest.TestCase):
    def test_full_title(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            Commit(type="feat", scope="api", breaking=True, description="drop v1 endpoints"),
        )

    def test_minimal_and_case_insensitive_type(self) -> None:
        commit = parse_commit_title("FIX: handle empty rows")
        self.assertEqual(commit, Commit("fix", None, False, "handle empty rows"))
        self.assertEqual(commit.bump, Bump.PATCH)

    def test_bump_levels(self) -> None:
        cases = {
            "feat: x": Bump.MINOR,
            "fix: x": Bump.PATCH,
            "perf(db): x": Bump.PATCH,
            "docs: x": Bump.NONE,
            "chore(deps): x": Bump.NONE,
            "docs!: x": Bump.MAJOR,
            "refactor(core/parser)!: x": Bump.MAJOR,
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(parse_commit_title(title).bump, expected)

    def test_rejects_malformed_titles(self) -> None:
        bad = [
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:x",
            "feat : x",
            "feat:  x",
            "feat: x ",
            "feat: x\n",
            "feat: x\nmore",
            "feat: x\r",
            "feat(): x",
            "feat( ): x",
            "feat(a)(b): x",
            "feat(a: x",
            "feat!(a): x",
            "feat!!: x",
            "1feat: x",
            "-feat: x",
            "BREAKING CHANGE: x",
            "Merge branch 'main'",
            " feat: x",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"feat: x"):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_commit_title(value)


class TestComputeNextVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bump("0.9.9", ["fix!: a"]), "1.0.0")

    def test_highest_bump_wins_regardless_of_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat(ui): c", "chore: d"]
        result = compute_next_version("1.2.3", titles)
        self.assertEqual(result.bump, Bump.MINOR)
        self.assertEqual(str(result.next), "1.3.0")
        self.assertEqual(compute_next_version("1.2.3", list(reversed(titles))).next, result.next)
        self.assertEqual([c.type for c in result.commits], ["docs", "fix", "feat", "chore"])

    def test_result_fields_and_determinism(self) -> None:
        result = compute_next_version(Version.parse("1.0.0+build.1"), ("fix: a",))
        self.assertEqual(result.current, Version(1, 0, 0, (), ("build", "1")))
        self.assertEqual(result.next, Version(1, 0, 1))
        self.assertEqual(result, compute_next_version("1.0.0+build.1", iter(["fix: a"])))

    def test_no_bump_returns_current(self) -> None:
        for titles in ([], ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                result = compute_next_version("1.2.3-rc.1", titles, prerelease="rc")
                self.assertEqual(result.bump, Bump.NONE)
                self.assertEqual(result.next, result.current)

    def test_finalising_a_prerelease(self) -> None:
        self.assertEqual(bump("1.2.0-rc.1", ["fix: a"]), "1.2.0")
        self.assertEqual(bump("1.2.0-rc.1", ["feat: a"]), "1.2.0")
        self.assertEqual(bump("1.2.3-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("2.0.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("1.2.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("1.2.3-rc.1+b", ["fix: a"]), "1.2.3")

    def test_starting_a_prerelease(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"], "rc"), "1.2.4-rc.1")
        self.assertEqual(bump("1.2.3", ["feat: a"], "beta"), "1.3.0-beta.1")
        self.assertEqual(bump("1.2.3+b", ["feat!: a"], "alpha"), "2.0.0-alpha.1")

    def test_continuing_a_prerelease(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")
        self.assertEqual(bump("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.3.0-alpha.4", ["fix: a"], "beta"), "1.3.0-beta.1")
        self.assertEqual(bump("1.3.0-rc.2", ["feat!: a"], "rc"), "2.0.0-rc.1")
        self.assertEqual(bump("1.3.1-rc.2", ["feat: a"], "rc"), "1.4.0-rc.1")

    def test_rejects_prerelease_that_goes_backwards(self) -> None:
        with self.assertRaises(SemverBumpError):
            compute_next_version("1.3.0-beta.2", ["fix: a"], prerelease="alpha")

    def test_rejects_invalid_prerelease_label(self) -> None:
        for label in ("", "1", "rc.1", "r c", "rc\n", "-rc", "ä", 1, True):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                compute_next_version("1.0.0", ["fix: a"], prerelease=label)

    def test_rejects_invalid_current(self) -> None:
        for current in ("v1.0.0", "1.0", None, 1):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                compute_next_version(current, ["fix: a"])

    def test_rejects_invalid_titles_container(self) -> None:
        for titles in ("fix: a", b"fix: a", None, 3):
            with self.subTest(titles=titles), self.assertRaises(SemverBumpError):
                compute_next_version("1.0.0", titles)

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, r"^commit 2: "):
            compute_next_version("1.0.0", ["fix: a", "feat: b", "oops", "fix: c"])
        with self.assertRaisesRegex(SemverBumpError, r"^commit 0: "):
            compute_next_version("1.0.0", [None])


if __name__ == "__main__":
    unittest.main()
