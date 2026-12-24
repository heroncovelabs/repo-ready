import json
import unittest

from repo_ready.lockfile_reconciler_l23_a01 import (
    DriftEntry,
    LockDriftReport,
    LockfileError,
    Pin,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_a01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionError,
    SpecifierSet,
    Version,
    resolve,
)


def ok(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(version)


class TestVersion(unittest.TestCase):
    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev1", "1.0a1", "1.0b1", "1.0rc1", "1.0", "1.0+abc", "1.0+1",
            "1.0.post1", "1.1", "1!0.1",
        ]
        parsed = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_equality_and_normalisation(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(str(Version.parse("v1.0-ALPHA.2")), "1.0a2")
        self.assertEqual(str(Version.parse("1.0-3")), "1.0.post3")

    def test_invalid_version(self) -> None:
        for text in ("", "abc", "1..0", "1.0-"):
            with self.subTest(text=text), self.assertRaises(InvalidVersion):
                Version.parse(text)


class TestSpecifierSet(unittest.TestCase):
    def test_compatible_release(self) -> None:
        self.assertTrue(ok("~=2.2", "2.2"))
        self.assertTrue(ok("~=2.2", "2.9"))
        self.assertFalse(ok("~=2.2", "3.0"))
        self.assertFalse(ok("~=2.2", "2.1"))
        self.assertTrue(ok("~=1.4.5", "1.4.9"))
        self.assertFalse(ok("~=1.4.5", "1.5.0"))

    def test_operators(self) -> None:
        self.assertTrue(ok("==1.0", "1.0.0+local"))
        self.assertTrue(ok("==1.*", "1.9"))
        self.assertFalse(ok("!=1.*", "1.9"))
        self.assertTrue(ok("!=1.0", "1.1"))
        self.assertTrue(ok(">=1,<=2", "2.0"))
        self.assertFalse(ok(">1", "1.0"))
        self.assertFalse(ok("<2", "2.0rc1"))
        self.assertFalse(ok(">1.0", "1.0.post1"))
        self.assertTrue(ok(">1.0", "1.1.post1"))
        self.assertTrue(ok("", "0.1"))

    def test_invalid_specifiers(self) -> None:
        for spec in ("~=1", "1.0", ">=1.*", ">=abc", ">=1,", "===1.0", ">=1+x"):
            with self.subTest(spec=spec), self.assertRaises(InvalidSpecifier):
                SpecifierSet.parse(spec)


class TestResolve(unittest.TestCase):
    def test_picks_highest_across_transitive_graph(self) -> None:
        index = {
            "app": {"1.0": {"Lib_X": "~=1.1"}},
            "lib-x": {"1.0": {}, "1.1": {"core": ""}, "1.5": {"core": "<2"}, "2.0": {}},
            "core": {"1.0": {}, "2.0": {}},
        }
        self.assertEqual(
            resolve({"app": ""}, index), {"app": "1.0", "core": "1.0", "lib-x": "1.5"}
        )

    def test_diamond_conflict_backtracks(self) -> None:
        index = {
            "a": {"1.0": {"d": "<2"}, "2.0": {"d": ">=2"}},
            "b": {"1.0": {"d": "<2"}},
            "d": {"1.0": {}, "2.0": {}},
        }
        self.assertEqual(
            resolve({"a": "", "b": ""}, index), {"a": "1.0", "b": "1.0", "d": "1.0"}
        )

    def test_unsatisfiable_diamond_is_explained(self) -> None:
        index = {
            "a": {"1.0": {"d": ">=2"}},
            "b": {"1.0": {"d": "<2"}},
            "d": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as caught:
            resolve({"a": "", "b": ""}, index)
        self.assertEqual(
            caught.exception.conflicts,
            (
                "no version of d satisfies >=2 (required by a 1.0), "
                "<2 (required by b 1.0); available: 1.0, 2.0",
            ),
        )

    def test_conflict_with_selected_version_is_explained(self) -> None:
        index = {"a": {"1.0": {}}, "b": {"1.0": {"a": ">=2"}}}
        with self.assertRaisesRegex(ResolutionError, "b 1.0 requires a >=2, but a 1.0"):
            resolve({"a": "", "b": ""}, index)

    def test_missing_package(self) -> None:
        with self.assertRaisesRegex(ResolutionError, "ghost is not in the index"):
            resolve({"ghost": ""}, {})

    def test_prereleases_are_a_last_resort(self) -> None:
        index = {"a": {"1.0": {}, "2.0rc1": {}}}
        self.assertEqual(resolve({"a": ""}, index), {"a": "1.0"})
        self.assertEqual(resolve({"a": ">1.0"}, index), {"a": "2.0rc1"})
        self.assertEqual(resolve({"a": ">=1.0rc1"}, index), {"a": "2.0rc1"})

    def test_cycles_and_long_chains(self) -> None:
        cycle = {"a": {"1": {"b": ""}}, "b": {"1": {"a": "==1"}}}
        self.assertEqual(resolve({"a": ""}, cycle), {"a": "1", "b": "1"})
        chain = {f"p{i}": {"1": {f"p{i + 1}": ""}} for i in range(1200)}
        chain["p1200"] = {"1": {}}
        self.assertEqual(len(resolve({"p0": ""}, chain)), 1201)


class TestParseLockfile(unittest.TestCase):
    def test_hashes_continuations_comments_and_markers(self) -> None:
        text = (
            "# header\n"
            "--index-url https://example.invalid/simple\n"
            "Foo_Bar[x]==1.0 ; python_version >= '3' \\\n"
            "    --hash=sha256:BB \\\n"
            "    --hash sha256:aa  # trailing\n"
            "\n"
            "baz==2.0\n"
        )
        self.assertEqual(
            parse_lockfile(text),
            {
                "foo-bar": Pin("foo-bar", "1.0", ("sha256:aa", "sha256:bb")),
                "baz": Pin("baz", "2.0"),
            },
        )

    def test_errors(self) -> None:
        for text in (
            "a>=1",
            "a===1",
            "a==1.*",
            "a==1 --hash=sha256:zz",
            "-r other.txt",
            "a==1\nA==2",
        ):
            with self.subTest(text=text), self.assertRaises(LockfileError):
                parse_lockfile(text)


class TestDriftAndReports(unittest.TestCase):
    def setUp(self) -> None:
        old = parse_lockfile(
            "up==1.9\ndown==2.0\ngone==1.0\nsame==1.0\n"
            "hashed==1.0 --hash=sha256:aa\n"
        )
        new = parse_lockfile(
            "up==1.10\ndown==1.0\nfresh==1.0\nsame==1.0.0\n"
            "hashed==1.0 --hash=sha256:bb\n"
        )
        self.report = detect_drift(old, new)

    def test_classification_sorted_by_name(self) -> None:
        self.assertEqual(
            [(e.name, e.kind) for e in self.report.entries],
            [
                ("down", "downgraded"),
                ("fresh", "added"),
                ("gone", "removed"),
                ("hashed", "hash-mismatched"),
                ("up", "upgraded"),
            ],
        )

    def test_json(self) -> None:
        payload = json.loads(render_json(self.report))
        self.assertTrue(payload["has_drift"])
        self.assertEqual(payload["summary"]["hash-mismatched"], 1)
        self.assertEqual(payload["entries"][3]["old_hashes"], ["sha256:aa"])
        self.assertEqual(payload["entries"][3]["new_hashes"], ["sha256:bb"])

    def test_renderers_sort_entries(self) -> None:
        report = LockDriftReport(
            (
                DriftEntry("b", "added", None, "1"),
                DriftEntry("a", "removed", "1", None, ("sha256:aa",)),
            )
        )
        self.assertEqual(
            render_markdown(report),
            "# Lockfile drift report\n\n"
            "| Package | Change | Old version | New version | Old hashes | New hashes |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| a | removed | 1 | - | sha256:aa | - |\n"
            "| b | added | - | 1 | - | - |\n",
        )
        names = [e["name"] for e in json.loads(render_json(report))["entries"]]
        self.assertEqual(names, ["a", "b"])

    def test_no_drift(self) -> None:
        report = detect_drift({}, {})
        self.assertEqual(
            render_markdown(report), "# Lockfile drift report\n\nNo drift detected.\n"
        )
        self.assertFalse(json.loads(render_json(report))["has_drift"])


if __name__ == "__main__":
    unittest.main()
