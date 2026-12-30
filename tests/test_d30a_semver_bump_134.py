import dataclasses
import unittest

from repo_ready.d30a_semver_bump_134 import (
    BumpLevel,
    BumpResult,
    Commit,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)


def bump(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(next_version(current, titles, prerelease).version)


class TestParseVersion(unittest.TestCase):
    def test_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")
        self.assertTrue(version.is_prerelease)

    def test_round_trip(self) -> None:
        for text in ("0.0.0", "10.20.30", "1.0.0-alpha-a.b-c", "1.0.0+001", "1.0.0-x-y.0a"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_large_numbers(self) -> None:
        big = "99999999999999999999"
        self.assertEqual(parse_version(f"{big}.0.0").major, int(big))

    def test_rejects_malformed(self) -> None:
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
            "1.2.3-rc.",
            "1.2.3-.rc",
            "1.2.3-01",
            "1.2.3-rc.01",
            "1.2.3+a..b",
            "1.2.3-rc_1",
            "1.2.3+build!",
            "1.2.3-\N{LATIN SMALL LETTER E WITH ACUTE}",
            "\N{FULLWIDTH DIGIT ONE}.2.3",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", ["1.2.3"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)  # type: ignore[arg-type]


class TestVersionDataclass(unittest.TestCase):
    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]

    def test_rejects_invalid_fields(self) -> None:
        with self.assertRaises(ValueError):
            Version(-1, 0, 0)
        with self.assertRaises(TypeError):
            Version(True, 0, 0)
        with self.assertRaises(TypeError):
            Version(1, 0.0, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Version(1, 0, 0, ("01",))
        with self.assertRaises(ValueError):
            Version(1, 0, 0, ("",))
        with self.assertRaises(ValueError):
            Version(1, 0, 0, (), ("a b",))
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]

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
        keys = [parse_version(text).precedence_key for text in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))

    def test_build_ignored_for_precedence(self) -> None:
        self.assertEqual(
            parse_version("1.0.0+a").precedence_key,
            parse_version("1.0.0+b").precedence_key,
        )


class TestParseCommitTitle(unittest.TestCase):
    def test_plain(self) -> None:
        self.assertEqual(parse_commit_title("fix: handle nulls"), Commit("fix", None, False, "handle nulls"))

    def test_scope_and_breaking(self) -> None:
        commit = parse_commit_title("feat(api/v2)!: drop legacy endpoint")
        self.assertEqual(commit, Commit("feat", "api/v2", True, "drop legacy endpoint"))
        self.assertEqual(commit.level, BumpLevel.MAJOR)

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
                self.assertEqual(parse_commit_title(title).level, level)

    def test_unicode_description(self) -> None:
        description = "corrige caf\N{LATIN SMALL LETTER E WITH ACUTE}"
        self.assertEqual(parse_commit_title(f"fix: {description}").description, description)

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:x",
            "feat:  x",
            "feat: x ",
            "feat: x\n",
            "feat: x\ny",
            "feat: x\ry",
            "feat: x\ty",
            "feat: x\x85y",
            "feat: x\N{LINE SEPARATOR}y",
            " feat: x",
            "Feat: x",
            "FEAT: x",
            "feat(): x",
            "feat(API): x",
            "feat( api): x",
            "feat(api: x",
            "feat(a)(b): x",
            "feat!!: x",
            "feat !: x",
            "!: x",
            "feat-1: x",
            "BREAKING CHANGE: x",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(ValueError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertEqual(bump_level([]), BumpLevel.NONE)

    def test_highest_wins(self) -> None:
        self.assertEqual(bump_level(["docs: a", "fix: b", "feat: c", "fix: d"]), BumpLevel.MINOR)
        self.assertEqual(bump_level(["fix: a", "refactor!: b"]), BumpLevel.MAJOR)

    def test_accepts_generator(self) -> None:
        self.assertEqual(bump_level(t for t in ["fix: a"]), BumpLevel.PATCH)

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^commit 1: "):
            bump_level(["fix: a", "oops", "feat: b"])
        with self.assertRaisesRegex(TypeError, r"^commit 0: "):
            bump_level([42])  # type: ignore[list-item]

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("fix: a")


class TestNextVersionRelease(unittest.TestCase):
    def test_basic_bumps(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("1.2.3", ["feat!: a"]), "2.0.0")

    def test_zero_boundaries(self) -> None:
        self.assertEqual(bump("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bump("0.0.0", ["feat: a"]), "0.1.0")
        self.assertEqual(bump("0.9.9", ["fix!: a"]), "1.0.0")

    def test_large_numbers(self) -> None:
        self.assertEqual(bump("1.2.99999999999999999999", ["fix: a"]), "1.2.100000000000000000000")

    def test_no_releasable_commits_keeps_version(self) -> None:
        for titles in ([], ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                result = next_version("1.2.3+meta", titles)
                self.assertEqual(result.level, BumpLevel.NONE)
                self.assertEqual(str(result.version), "1.2.3+meta")
                self.assertFalse(result.changed)

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(bump("1.2.3+build.7", ["fix: a"]), "1.2.4")

    def test_result_fields_and_order(self) -> None:
        titles = ["feat: b", "docs: a", "fix: c"]
        result = next_version(Version(1, 0, 0), titles)
        self.assertIsInstance(result, BumpResult)
        self.assertEqual(result.current, Version(1, 0, 0))
        self.assertEqual(result.version, Version(1, 1, 0))
        self.assertEqual(result.level, BumpLevel.MINOR)
        self.assertEqual([c.description for c in result.commits], ["b", "a", "c"])
        self.assertTrue(result.changed)

    def test_deterministic(self) -> None:
        titles = ["fix: a", "feat(x): b"]
        self.assertEqual(next_version("1.0.0", titles), next_version("1.0.0", titles))

    def test_promote_prerelease(self) -> None:
        self.assertEqual(bump("1.3.0-rc.2", ["fix: a"]), "1.3.0")
        self.assertEqual(bump("1.3.0-rc.2", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("1.3.0-rc.2", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("2.0.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("1.3.1-rc.1", ["feat: a"]), "1.4.0")
        self.assertEqual(bump("1.3.1-rc.1", ["fix: a"]), "1.3.1")


class TestNextVersionPrerelease(unittest.TestCase):
    def test_start_prerelease(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"], "rc"), "1.2.4-rc.1")
        self.assertEqual(bump("1.2.3", ["feat: a"], "beta"), "1.3.0-beta.1")
        self.assertEqual(bump("1.2.3", ["feat!: a"], "alpha"), "2.0.0-alpha.1")

    def test_increment_counter(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")

    def test_label_without_counter(self) -> None:
        self.assertEqual(bump("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_dotted_label(self) -> None:
        self.assertEqual(bump("1.0.0", ["fix: a"], "beta.x"), "1.0.1-beta.x.1")
        self.assertEqual(bump("1.0.1-beta.x.1", ["fix: a"], "beta.x"), "1.0.1-beta.x.2")

    def test_advance_label(self) -> None:
        self.assertEqual(bump("1.3.0-alpha.4", ["fix: a"], "beta"), "1.3.0-beta.1")

    def test_base_moves_resets_counter(self) -> None:
        self.assertEqual(bump("1.3.0-rc.3", ["feat!: a"], "rc"), "2.0.0-rc.1")

    def test_backwards_label_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.3.0-beta.2", ["fix: a"], "alpha")

    def test_no_releasable_commits_ignores_label(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["docs: a"], "rc"), "1.3.0-rc.1")

    def test_invalid_label(self) -> None:
        for label in ("", "rc.", ".rc", "rc..1", "r c", "rc\n", "01", "rc_1"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                next_version("1.0.0", ["fix: a"], label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], 1)  # type: ignore[arg-type]


class TestNextVersionErrors(unittest.TestCase):
    def test_invalid_current(self) -> None:
        with self.assertRaises(ValueError):
            next_version("v1.0.0", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version((1, 0, 0), ["fix: a"])  # type: ignore[arg-type]

    def test_malformed_title(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^commit 2: "):
            next_version("1.0.0", ["fix: a", "feat: b", "feat b"])

    def test_single_string_titles(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")


class TestSortVersions(unittest.TestCase):
    def test_sorts_by_precedence_then_build(self) -> None:
        result = sort_versions(
            ["1.0.0+b", "1.0.0-rc.1", Version(0, 9, 0), "1.0.0+a", "1.0.0-beta.11", "1.0.0-beta.2"]
        )
        self.assertEqual(
            [str(v) for v in result],
            ["0.9.0", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0+a", "1.0.0+b"],
        )

    def test_empty(self) -> None:
        self.assertEqual(sort_versions([]), [])

    def test_order_independent(self) -> None:
        items = ["2.0.0", "1.0.0+x", "1.0.0", "1.0.0-0"]
        self.assertEqual(sort_versions(items), sort_versions(list(reversed(items))))

    def test_malformed_entry(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^version 1: "):
            sort_versions(["1.0.0", "1.0"])
        with self.assertRaises(TypeError):
            sort_versions("1.0.0")


if __name__ == "__main__":
    unittest.main()
