import dataclasses
import itertools
import unittest

from repo_ready.d30b_semver_bump_094 import (
    BumpKind,
    BumpResult,
    CommitTitle,
    SemverBumpError,
    Version,
    classify_commits,
    compare_versions,
    next_version,
    parse_commit_title,
    parse_version,
)


def bump(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(next_version(current, titles, prerelease).next)


class TestParseVersion(unittest.TestCase):
    def test_core_prerelease_and_build(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")

    def test_round_trip(self) -> None:
        for text in ("0.0.0", "10.20.30", "1.0.0-alpha", "1.0.0-0.3.7", "1.0.0-x-y.1", "1.0.0+001"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_large_numbers(self) -> None:
        self.assertEqual(parse_version("99999999999999999999.0.0").major, 99999999999999999999)

    def test_malformed(self) -> None:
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
            "1.2.3-",
            "1.2.3+",
            "1.2.3-rc..1",
            "1.2.3-rc.01",
            "1.2.3-rc.",
            "1.2.3+build..1",
            "1.2.3-rc_1",
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "1.2.3-rc\n",
            "1.2.3+b\n",
            "1.2.3-é",
            "１.2.3",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(SemverBumpError):
                    parse_version(text)

    def test_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", ["1.2.3"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_version(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SemverBumpError, ValueError))


class TestVersionValidation(unittest.TestCase):
    def test_rejects_bad_fields(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1.0, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]
        for prerelease in (("",), ("01",), ("rc.1",), ("a b",), ("rc\n",)):
            with self.subTest(prerelease=prerelease):
                with self.assertRaises(SemverBumpError):
                    Version(1, 0, 0, prerelease)
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, (), ("",))

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]


class TestCompareVersions(unittest.TestCase):
    def test_spec_precedence_chain(self) -> None:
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
        versions = [parse_version(text) for text in ordered]
        for low, high in itertools.combinations(versions, 2):
            with self.subTest(low=str(low), high=str(high)):
                self.assertEqual(compare_versions(low, high), -1)
                self.assertEqual(compare_versions(high, low), 1)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(compare_versions(parse_version("1.0.0+a"), parse_version("1.0.0+b")), 0)


class TestParseCommitTitle(unittest.TestCase):
    def test_full_title(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            CommitTitle("feat", "api", True, "drop v1 endpoints"),
        )

    def test_minimal_title(self) -> None:
        commit = parse_commit_title("fix: handle empty list")
        self.assertEqual(commit, CommitTitle("fix", None, False, "handle empty list"))
        self.assertEqual(commit.bump, BumpKind.PATCH)

    def test_bump_per_type(self) -> None:
        cases = {
            "feat: x": BumpKind.MINOR,
            "fix: x": BumpKind.PATCH,
            "perf: x": BumpKind.PATCH,
            "docs: x": BumpKind.NONE,
            "chore(deps): x": BumpKind.NONE,
            "docs!: x": BumpKind.MAJOR,
            "fix(core)!: x": BumpKind.MAJOR,
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(parse_commit_title(title).bump, expected)

    def test_malformed(self) -> None:
        bad = [
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:x",
            "feat:  x",
            "feat: x ",
            "Feat: x",
            "feat(): x",
            "feat(a b): x",
            "feat(api: x",
            "feat!!: x",
            "feat !: x",
            " feat: x",
            "feat: x\n",
            "feat: x\nmore",
            "BREAKING CHANGE: x",
            "fe at: x",
            "1feat: x",
        ]
        for title in bad:
            with self.subTest(title=title):
                with self.assertRaises(SemverBumpError):
                    parse_commit_title(title)

    def test_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestClassifyCommits(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertEqual(classify_commits([]), BumpKind.NONE)
        self.assertEqual(classify_commits(()), BumpKind.NONE)

    def test_strongest_wins_regardless_of_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c", "refactor!: d"]
        for perm in itertools.permutations(titles):
            with self.subTest(perm=perm):
                self.assertEqual(classify_commits(list(perm)), BumpKind.MAJOR)

    def test_reports_index_of_malformed_title(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            classify_commits(["fix: ok", "not a commit"])
        self.assertEqual(str(ctx.exception), "titles[1] is not a conventional commit")
        with self.assertRaises(TypeError) as ctx:
            classify_commits(["fix: ok", 3])  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "titles[1] must be a str")

    def test_rejects_non_sequence(self) -> None:
        for value in ("feat: x", b"feat: x", None, {"feat: x"}, iter(["feat: x"])):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    classify_commits(value)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(bump("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bump("0.9.9", ["feat(x)!: a"]), "1.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        for titles in ([], ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                result = next_version("1.2.3+meta", titles, prerelease="rc")
                self.assertEqual(result.bump, BumpKind.NONE)
                self.assertEqual(result.next, result.previous)
                self.assertFalse(result.changed)

    def test_result_shape(self) -> None:
        result = next_version("1.2.3", ["feat: a"])
        self.assertEqual(
            result, BumpResult(Version(1, 2, 3), Version(1, 3, 0), BumpKind.MINOR)
        )
        self.assertTrue(result.changed)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.bump = BumpKind.NONE  # type: ignore[misc]

    def test_accepts_version_instance(self) -> None:
        self.assertEqual(str(next_version(Version(1, 0, 0), ["fix: a"]).next), "1.0.1")

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(bump("1.2.3+build.7", ["fix: a"]), "1.2.4")

    def test_finalise_pending_prerelease(self) -> None:
        self.assertEqual(bump("1.2.0-rc.1", ["fix: a"]), "1.2.0")
        self.assertEqual(bump("1.2.0-rc.1", ["feat: a"]), "1.2.0")
        self.assertEqual(bump("1.2.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("1.2.1-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("2.0.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("1.2.3-rc.1", ["fix: a"]), "1.2.3")

    def test_start_prerelease(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"], "rc"), "1.2.4-rc.1")
        self.assertEqual(bump("1.2.3", ["feat: a"], "beta"), "1.3.0-beta.1")
        self.assertEqual(bump("1.2.3", ["fix!: a"], "alpha"), "2.0.0-alpha.1")

    def test_increment_prerelease_counter(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")
        self.assertEqual(bump("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.3.0-alpha.4", ["fix: a"], "beta"), "1.3.0-beta.1")

    def test_prerelease_escalates_to_new_target(self) -> None:
        self.assertEqual(bump("1.3.1-rc.2", ["feat: a"], "rc"), "1.4.0-rc.1")
        self.assertEqual(bump("1.3.0-rc.2", ["feat!: a"], "rc"), "2.0.0-rc.1")

    def test_prerelease_must_outrank_current(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-beta.1", ["fix: a"], prerelease="alpha")

    def test_invalid_prerelease_label(self) -> None:
        for label in ("", "1", "01", "rc.1", "rc ", "rc\n", "r_c", ".rc"):
            with self.subTest(label=label):
                with self.assertRaises(SemverBumpError):
                    next_version("1.0.0", ["fix: a"], prerelease=label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]

    def test_invalid_current(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_malformed_title_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["feat: ok", "oops"])

    def test_deterministic(self) -> None:
        titles = ["fix: a", "feat(ui): b", "docs: c"]
        first = next_version("0.4.2", titles, prerelease="rc")
        for perm in itertools.permutations(titles):
            with self.subTest(perm=perm):
                self.assertEqual(next_version("0.4.2", list(perm), prerelease="rc"), first)
        self.assertEqual(str(first.next), "0.5.0-rc.1")


if __name__ == "__main__":
    unittest.main()
