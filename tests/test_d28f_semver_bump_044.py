import unittest

from repo_ready.d28f_semver_bump_044 import (
    Bump,
    ConventionalCommit,
    SemverBumpError,
    Version,
    next_version,
    parse_commit_title,
    sort_versions,
)


def bumped(current: str, titles: list[str], **kwargs) -> str:
    return str(next_version(current, titles, **kwargs).next)


class TestVersion(unittest.TestCase):
    def test_parse_round_trip(self) -> None:
        for text in ("0.0.0", "1.2.3", "1.0.0-alpha", "1.0.0-rc.1", "1.0.0-0.3.7", "1.0.0-x-y.7+build.001", "2.0.0+sha.5114f85"):
            with self.subTest(text=text):
                self.assertEqual(str(Version.parse(text)), text)

    def test_parse_fields(self) -> None:
        version = Version.parse("10.20.30-rc.1+exp.sha")
        self.assertEqual(version, Version(10, 20, 30, ("rc", "1"), ("exp", "sha")))
        self.assertEqual(version.core, Version(10, 20, 30))

    def test_large_numbers(self) -> None:
        big = 2**64
        self.assertEqual(Version.parse(f"{big}.0.0").major, big)

    def test_rejects_malformed_strings(self) -> None:
        bad = [
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            " 1.2.3",
            "1.2.3 ",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "1.2.3-",
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3+",
            "1.2.3+a..b",
            "1.2.3-rc_1",
            "-1.2.3",
            "1.2.3\n",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                Version.parse(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", ["1.2.3"]):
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
            (1, 0, 0, ("rc", 1)),
            (1, 0, 0, (), ("a b",)),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(SemverBumpError):
                Version(*args)
        self.assertEqual(Version(1, 0, 0, (), ("001",)).build, ("001",))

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
        keys = [Version.parse(text).precedence_key() for text in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(Version.parse("1.0.0+a").precedence_key(), Version.parse("1.0.0+b").precedence_key())

    def test_sort_versions_is_deterministic(self) -> None:
        texts = ["1.0.0+b", "1.0.0-rc.1", "0.9.0", "1.0.0+a", "1.0.0", "1.0.0-beta.11", "1.0.0-beta.2"]
        versions = [Version.parse(text) for text in texts]
        expected = ["0.9.0", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0", "1.0.0+a", "1.0.0+b"]
        self.assertEqual([str(v) for v in sort_versions(versions)], expected)
        self.assertEqual(sort_versions(reversed(versions)), sort_versions(versions))
        self.assertEqual(sort_versions([]), [])

    def test_sort_versions_rejects_non_versions(self) -> None:
        with self.assertRaises(SemverBumpError):
            sort_versions(["1.0.0"])


class TestParseCommitTitle(unittest.TestCase):
    def test_simple(self) -> None:
        self.assertEqual(parse_commit_title("feat: add exporter"), ConventionalCommit("feat", None, False, "add exporter"))

    def test_scope_breaking_and_case(self) -> None:
        commit = parse_commit_title("  Fix( api )!: drop v1 endpoint \n")
        self.assertEqual(commit, ConventionalCommit("fix", "api", True, "drop v1 endpoint"))
        self.assertIs(commit.bump, Bump.MAJOR)

    def test_bump_per_type(self) -> None:
        cases = {
            "feat: x": Bump.MINOR,
            "fix: x": Bump.PATCH,
            "perf: x": Bump.PATCH,
            "docs: x": Bump.NONE,
            "chore(deps): x": Bump.NONE,
            "refactor!: x": Bump.MAJOR,
            "feature: x": Bump.NONE,
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).bump, expected)

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "   ",
            "add exporter",
            "Merge branch 'main' into dev",
            "feat:",
            "feat: ",
            "feat:no space",
            "feat :x",
            "feat(): x",
            "feat( ): x",
            "feat(a)(b): x",
            "feat(a\nb): x",
            "feat!!: x",
            "1feat: x",
            "feat: first line\nsecond line",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"feat: x"):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_commit_title(value)


class TestNextVersionReleases(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bumped("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bumped("1.2.3", ["feat: a"]), "1.3.0")
        self.assertEqual(bumped("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(bumped("1.2.3", ["perf(io): a"]), "1.2.4")

    def test_highest_bump_wins_regardless_of_order(self) -> None:
        titles = ["fix: a", "feat(cli)!: b", "docs: c", "feat: d"]
        self.assertEqual(bumped("1.2.3", titles), "2.0.0")
        self.assertEqual(bumped("1.2.3", list(reversed(titles))), "2.0.0")

    def test_result_fields(self) -> None:
        result = next_version(Version.parse("1.2.3+build.7"), ["docs: a", "fix: b"])
        self.assertEqual(result.current, Version(1, 2, 3, (), ("build", "7")))
        self.assertEqual(result.next, Version(1, 2, 4))
        self.assertIs(result.bump, Bump.PATCH)
        self.assertEqual([c.type for c in result.commits], ["docs", "fix"])
        self.assertEqual(result.ignored, ())

    def test_no_releasable_commits(self) -> None:
        for titles in ([], ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                result = next_version("1.2.3-rc.1", titles, prerelease="rc")
                self.assertEqual(result.next, result.current)
                self.assertIs(result.bump, Bump.NONE)

    def test_major_zero_breaking_bumps_minor(self) -> None:
        result = next_version("0.4.2", ["feat!: a"])
        self.assertEqual(str(result.next), "0.5.0")
        self.assertIs(result.bump, Bump.MINOR)
        self.assertEqual(bumped("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bumped("0.0.0", ["feat: a"]), "0.1.0")

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(bumped("1.2.3+sha.abc", ["fix: a"]), "1.2.4")

    def test_large_numbers(self) -> None:
        big = 2**64
        self.assertEqual(bumped(f"1.2.{big}", ["fix: a"]), f"1.2.{big + 1}")

    def test_accepts_generators(self) -> None:
        self.assertEqual(bumped("1.0.0", (t for t in ["feat: a"])), "1.1.0")


class TestNextVersionPrereleases(unittest.TestCase):
    def test_release_to_prerelease(self) -> None:
        self.assertEqual(bumped("1.2.3", ["feat: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(bumped("1.2.3", ["fix!: a"], prerelease="beta"), "2.0.0-beta.1")

    def test_counter_advances_when_core_covers_bump(self) -> None:
        self.assertEqual(bumped("1.3.0-rc.1", ["feat: a"], prerelease="rc"), "1.3.0-rc.2")
        self.assertEqual(bumped("1.3.0-rc.9", ["fix: a"], prerelease="rc"), "1.3.0-rc.10")
        self.assertEqual(bumped("2.0.0-rc.1", ["feat!: a"], prerelease="rc"), "2.0.0-rc.2")
        self.assertEqual(bumped("1.3.0-rc.1.extra", ["fix: a"], prerelease="rc"), "1.3.0-rc.2")

    def test_core_moves_for_bigger_bump(self) -> None:
        self.assertEqual(bumped("1.3.0-rc.4", ["feat!: a"], prerelease="rc"), "2.0.0-rc.1")
        self.assertEqual(bumped("1.2.4-rc.2", ["feat: a"], prerelease="rc"), "1.3.0-rc.1")

    def test_label_without_counter_or_new_label(self) -> None:
        self.assertEqual(bumped("1.3.0-rc", ["fix: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(bumped("1.3.0-alpha.3", ["fix: a"], prerelease="beta"), "1.3.0-beta.1")

    def test_graduates_without_label(self) -> None:
        self.assertEqual(bumped("1.3.0-rc.2", ["fix: a"]), "1.3.0")
        self.assertEqual(bumped("1.3.0-rc.2", ["feat: a"]), "1.3.0")
        self.assertEqual(bumped("1.3.0-rc.2", ["feat!: a"]), "2.0.0")
        self.assertEqual(bumped("1.2.4-rc.1", ["feat: a"]), "1.3.0")

    def test_major_zero_prerelease(self) -> None:
        self.assertEqual(bumped("0.3.0-rc.1", ["feat!: a"], prerelease="rc"), "0.3.0-rc.2")
        self.assertEqual(bumped("0.3.1-rc.1", ["feat!: a"], prerelease="rc"), "0.4.0-rc.1")

    def test_rejects_lower_label(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-beta.1", ["fix: a"], prerelease="alpha")

    def test_rejects_invalid_labels(self) -> None:
        for label in ("", "1", "01", "rc.1", "r c", "rc+1", 1, b"rc"):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], prerelease=label)


class TestNextVersionValidation(unittest.TestCase):
    def test_strict_rejects_malformed_title_with_index(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, "#1"):
            next_version("1.0.0", ["fix: a", "Merge branch 'x'"])

    def test_lenient_collects_ignored_titles_in_order(self) -> None:
        titles = ["Merge pull request #1", "fix: a", "wip", "feat: b"]
        result = next_version("1.0.0", titles, strict=False)
        self.assertEqual(str(result.next), "1.1.0")
        self.assertEqual(result.ignored, ("Merge pull request #1", "wip"))
        self.assertEqual([c.description for c in result.commits], ["a", "b"])

    def test_lenient_with_only_malformed_titles(self) -> None:
        result = next_version("1.0.0", ["wip"], strict=False)
        self.assertEqual(result.next, result.current)
        self.assertEqual(result.ignored, ("wip",))

    def test_rejects_non_string_titles_even_when_lenient(self) -> None:
        for strict in (True, False):
            with self.subTest(strict=strict), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a", None], strict=strict)

    def test_rejects_bad_titles_container(self) -> None:
        for titles in ("fix: a", b"fix: a", None, 5):
            with self.subTest(titles=titles), self.assertRaises(SemverBumpError):
                next_version("1.0.0", titles)

    def test_rejects_bad_current(self) -> None:
        for current in ("1.0", "v1.0.0", None, 1):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                next_version(current, ["fix: a"])

    def test_rejects_non_bool_strict(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], strict=0)

    def test_is_deterministic(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        self.assertEqual(next_version("1.0.0", titles), next_version("1.0.0", titles))


if __name__ == "__main__":
    unittest.main()
