import dataclasses
import unittest

from repo_ready.d30a_semver_bump_074 import (
    Bump,
    BumpResult,
    CommitTitle,
    Version,
    bump_for,
    compare_versions,
    next_version,
    parse_commit_title,
    parse_version,
)


def bumped(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(next_version(current, titles, prerelease).next)


class TestParseVersion(unittest.TestCase):
    def test_core_prerelease_and_build(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        self.assertEqual(
            parse_version("1.2.3-rc.1+build.007"),
            Version(1, 2, 3, ("rc", "1"), ("build", "007")),
        )
        self.assertEqual(parse_version("1.0.0-x-y.0a"), Version(1, 0, 0, ("x-y", "0a")))

    def test_round_trip(self) -> None:
        for text in ("0.0.0", "10.20.30", "1.0.0-alpha.1", "1.0.0+meta", "2.0.0-0.3.7+exp.sha.5114f85"):
            self.assertEqual(str(parse_version(text)), text)

    def test_large_numbers(self) -> None:
        big = "9" * 30
        self.assertEqual(parse_version(f"{big}.0.0").major, int(big))

    def test_malformed(self) -> None:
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
            "1.2.3-rc..1",
            "1.2.3-.rc",
            "1.2.3-rc.",
            "1.2.3-01",
            "1.2.3-rc.01",
            "1.2.3+build..1",
            "1.2.3-rc_1",
            "1.2.3-ré",
            "١.2.3",
            "a.b.c",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_version(text)

    def test_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", (1, 2, 3)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)  # type: ignore[arg-type]


class TestVersionDataclass(unittest.TestCase):
    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]

    def test_rejects_bad_fields(self) -> None:
        with self.assertRaises(ValueError):
            Version(-1, 0, 0)
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1.0, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, 0, (1,))  # type: ignore[arg-type]
        for prerelease in (("",), ("01",), ("a.b",), ("a b",)):
            with self.subTest(prerelease=prerelease), self.assertRaises(ValueError):
                Version(1, 0, 0, prerelease)
        with self.assertRaises(ValueError):
            Version(1, 0, 0, (), ("",))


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
        versions = [parse_version(text) for text in ordered]
        for low, high in zip(versions, versions[1:]):
            with self.subTest(low=str(low), high=str(high)):
                self.assertEqual(compare_versions(low, high), -1)
                self.assertEqual(compare_versions(high, low), 1)

    def test_numeric_before_alphanumeric(self) -> None:
        self.assertEqual(compare_versions(parse_version("1.0.0-1"), parse_version("1.0.0-a")), -1)

    def test_build_metadata_ignored(self) -> None:
        a, b = parse_version("1.0.0+a"), parse_version("1.0.0+b")
        self.assertEqual(compare_versions(a, b), 0)
        self.assertNotEqual(a, b)


class TestParseCommitTitle(unittest.TestCase):
    def test_plain(self) -> None:
        self.assertEqual(
            parse_commit_title("fix: handle empty input"),
            CommitTitle("fix", None, False, "handle empty input"),
        )

    def test_scope_and_breaking(self) -> None:
        commit = parse_commit_title("feat(api/v2)!: drop legacy field")
        self.assertEqual(commit, CommitTitle("feat", "api/v2", True, "drop legacy field"))
        self.assertIs(commit.bump, Bump.MAJOR)

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: x").type, "feat")

    def test_bump_per_type(self) -> None:
        expected = {
            "feat": Bump.MINOR,
            "fix": Bump.PATCH,
            "perf": Bump.PATCH,
            "docs": Bump.NONE,
            "chore": Bump.NONE,
            "refactor": Bump.NONE,
            "build": Bump.NONE,
            "ci": Bump.NONE,
            "revert": Bump.NONE,
            "style": Bump.NONE,
            "test": Bump.NONE,
        }
        for commit_type, bump in expected.items():
            with self.subTest(commit_type=commit_type):
                self.assertIs(parse_commit_title(f"{commit_type}: x").bump, bump)
                self.assertIs(parse_commit_title(f"{commit_type}!: x").bump, Bump.MAJOR)

    def test_malformed(self) -> None:
        bad = [
            "",
            "fix",
            "fix:",
            "fix: ",
            "fix:no space",
            "fix:  two spaces",
            "fix: trailing ",
            "fix: line\n",
            "fix: two\nlines",
            "fix: tab\there",
            "fix: line" + chr(0x2028) + "separator",
            "fix: next\x85line",
            "fix: \xa0leading",
            "fix: trailing" + chr(0x3000),
            " fix: leading",
            "fix (scope): x",
            "fix(): x",
            "fix(sc ope): x",
            "fix((scope)): x",
            "fix(scope: x",
            "fix!!: x",
            "fix(scope)!x",
            "!: x",
            "fi-x: x",
            "fix2: x",
            "feature: x",
            "wip: x",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(ValueError):
                parse_commit_title(title)

    def test_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestBumpFor(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertIs(bump_for([]), Bump.NONE)

    def test_largest_wins(self) -> None:
        commits = [parse_commit_title(t) for t in ("docs: a", "fix: b", "feat: c", "chore: d")]
        self.assertIs(bump_for(commits), Bump.MINOR)


class TestNextVersionRelease(unittest.TestCase):
    def test_patch_minor_major(self) -> None:
        self.assertEqual(bumped("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bumped("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(bumped("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(bumped("1.2.3", ["fix: a", "refactor!: b"]), "2.0.0")

    def test_from_zero(self) -> None:
        self.assertEqual(bumped("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bumped("0.0.0", ["feat: a"]), "0.1.0")
        self.assertEqual(bumped("0.9.9", ["feat!: a"]), "1.0.0")

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(bumped("1.2.3+build.5", ["fix: a"]), "1.2.4")

    def test_no_releasable_commits_keeps_version(self) -> None:
        for titles in ([], ["docs: a", "chore(deps): b"]):
            with self.subTest(titles=titles):
                result = next_version("1.2.3-rc.1+meta", titles, prerelease="rc")
                self.assertIs(result.bump, Bump.NONE)
                self.assertEqual(result.next, result.current)
                self.assertFalse(result.changed)

    def test_result_fields_keep_input_order(self) -> None:
        result = next_version(Version(1, 0, 0), iter(["feat(b): two", "fix(a): one"]))
        self.assertEqual(
            result,
            BumpResult(
                Version(1, 0, 0),
                Version(1, 1, 0),
                Bump.MINOR,
                (CommitTitle("feat", "b", False, "two"), CommitTitle("fix", "a", False, "one")),
            ),
        )
        self.assertTrue(result.changed)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.bump = Bump.MAJOR  # type: ignore[misc]

    def test_deterministic(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        first = next_version("2.3.4", titles)
        self.assertEqual(first, next_version("2.3.4", list(titles)))
        self.assertEqual(str(first.next), "2.4.0")

    def test_graduate_prerelease(self) -> None:
        self.assertEqual(bumped("1.2.0-rc.1", ["fix: a"]), "1.2.0")
        self.assertEqual(bumped("1.2.0-rc.1", ["feat: a"]), "1.2.0")
        self.assertEqual(bumped("1.2.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(bumped("1.2.3-rc.1", ["fix: a"]), "1.2.3")
        self.assertEqual(bumped("1.2.3-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(bumped("2.0.0-beta", ["feat!: a"]), "2.0.0")


class TestNextVersionPrerelease(unittest.TestCase):
    def test_start_prerelease(self) -> None:
        self.assertEqual(bumped("1.2.3", ["fix: a"], "rc"), "1.2.4-rc.1")
        self.assertEqual(bumped("1.2.3", ["feat: a"], "beta"), "1.3.0-beta.1")
        self.assertEqual(bumped("1.2.3", ["fix!: a"], "alpha"), "2.0.0-alpha.1")

    def test_increment_counter(self) -> None:
        self.assertEqual(bumped("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(bumped("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")
        self.assertEqual(bumped("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_switch_label_forward(self) -> None:
        self.assertEqual(bumped("1.3.0-beta.4", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_breaking_change_moves_prerelease_target(self) -> None:
        self.assertEqual(bumped("1.3.0-rc.2", ["feat!: a"], "rc"), "2.0.0-rc.1")
        self.assertEqual(bumped("1.3.1-rc.2", ["feat: a"], "rc"), "1.4.0-rc.1")

    def test_backwards_label_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not be greater"):
            next_version("1.3.0-rc.1", ["fix: a"], "beta")
        with self.assertRaisesRegex(ValueError, "not be greater"):
            next_version("1.3.0-rc.1.x", ["fix: a"], "rc")

    def test_invalid_label(self) -> None:
        for label in ("", "1", "01", "rc.1", "rc 1", "rc\n", "ré"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                next_version("1.0.0", ["fix: a"], label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], 1)  # type: ignore[arg-type]

    def test_hyphen_label_allowed(self) -> None:
        self.assertEqual(bumped("1.0.0", ["fix: a"], "pre-release"), "1.0.1-pre-release.1")


class TestNextVersionErrors(unittest.TestCase):
    def test_invalid_current(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_titles_must_not_be_single_string(self) -> None:
        for titles in ("fix: a", b"fix: a"):
            with self.subTest(titles=titles), self.assertRaises(TypeError):
                next_version("1.0.0", titles)  # type: ignore[arg-type]

    def test_malformed_title_reports_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^titles\[1\]: malformed"):
            next_version("1.0.0", ["fix: a", "not a commit"])
        with self.assertRaisesRegex(ValueError, r"^titles\[0\]: unknown commit type"):
            next_version("1.0.0", ["wip: a"])
        with self.assertRaisesRegex(TypeError, r"^titles\[2\]: "):
            next_version("1.0.0", ["fix: a", "feat: b", None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
