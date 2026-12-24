import json
import unittest

from repo_ready.lockfile_reconciler_l23_d01 import (
    DriftEntry,
    LockedPin,
    LockfileError,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_d01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    resolve,
)

V = Version.parse


def matches(spec: str, version: str, prereleases: bool = False) -> bool:
    return SpecifierSet.parse(spec).contains(V(version), prereleases)


class TestVersion(unittest.TestCase):
    def test_parse_components(self) -> None:
        version = V("1!2.3.4rc1.post2.dev3+local.7")
        self.assertEqual(version.epoch, 1)
        self.assertEqual(version.release, (2, 3, 4))
        self.assertEqual(version.pre, ("rc", 1))
        self.assertEqual(version.post, 2)
        self.assertEqual(version.dev, 3)
        self.assertEqual(version.local, ("local", 7))
        self.assertEqual(str(version), "1!2.3.4rc1.post2.dev3+local.7")

    def test_normalises_spellings(self) -> None:
        self.assertEqual(str(V("1.0-ALPHA.1")), "1.0a1")
        self.assertEqual(str(V("1.0-1")), "1.0.post1")
        self.assertEqual(V("1.0"), V("1.0.0"))
        self.assertEqual(hash(V("1.0")), hash(V("1.0.0")))

    def test_ordering(self) -> None:
        ordered = [
            "1.0.dev0",
            "1.0a1",
            "1.0a2.dev1",
            "1.0a2",
            "1.0b1",
            "1.0rc1",
            "1.0",
            "1.0+local",
            "1.0.post1.dev0",
            "1.0.post1",
            "1.1",
            "1.10",
            "1!0.1",
        ]
        versions = [V(text) for text in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_invalid_version(self) -> None:
        for text in ("", "abc", "1.0-foo", "1..0"):
            with self.subTest(text=text), self.assertRaises(InvalidVersion):
                V(text)


class TestSpecifiers(unittest.TestCase):
    def test_basic_operators(self) -> None:
        cases = [
            ("==1.2", "1.2.0", True),
            ("==1.2", "1.2.1", False),
            ("==1.2", "1.2+build5", True),
            ("==1.2.*", "1.2.9", True),
            ("==1.2.*", "1.3", False),
            ("!=1.2", "1.2", False),
            ("!=1.2", "1.3", True),
            ("!=1.2.*", "1.2.5", False),
            (">=1.2", "1.2", True),
            (">=1.2", "1.1.9", False),
            ("<=1.2", "1.2", True),
            ("<=1.2", "1.2.1", False),
            (">1.2", "1.2", False),
            (">1.2", "1.2.post1", False),
            (">1.2", "1.3", True),
            ("<2.0", "1.9", True),
            ("<2.0", "2.0", False),
            (">=1.0,<2.0,!=1.5", "1.5", False),
            (">=1.0,<2.0,!=1.5", "1.6", True),
            ("", "3.0", True),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertIs(matches(spec, version), expected)

    def test_compatible_release(self) -> None:
        cases = [
            ("~=1.4.2", "1.4.2", True),
            ("~=1.4.2", "1.4.9", True),
            ("~=1.4.2", "1.5.0", False),
            ("~=1.4.2", "1.4.1", False),
            ("~=1.4", "1.9", True),
            ("~=1.4", "2.0", False),
            ("~=1.4", "1.3", False),
            ("~=1.4.2", "1.4.3.post1", True),
            ("~=2.2.post3", "2.2.post4", True),
            ("~=2.2.post3", "3.0", False),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertIs(matches(spec, version), expected)

    def test_compatible_release_needs_two_segments(self) -> None:
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse("~=1")

    def test_prereleases_excluded_unless_requested(self) -> None:
        self.assertFalse(matches(">=1.0", "2.0a1"))
        self.assertTrue(matches(">=1.0", "2.0a1", prereleases=True))
        self.assertTrue(matches(">=2.0a1", "2.0b1"))
        self.assertFalse(matches("<2.0", "2.0rc1", prereleases=True))

    def test_invalid_specifiers(self) -> None:
        for text in ("1.0", "=>1.0", ">=1.*", ">=abc"):
            with self.subTest(text=text), self.assertRaises(InvalidSpecifier):
                Specifier.parse(text)


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitively(self) -> None:
        index = {
            "app": {"1.0": {"Lib_A": ">=1.1"}, "2.0": {"lib-a": "~=1.2"}},
            "lib-a": {"1.1": {}, "1.2.0": {"util": "<3"}, "1.3": {"util": "<3"}, "2.0": {}},
            "util": {"1.0": {}, "2.5": {}, "3.0": {}},
        }
        result = resolve({"app": ""}, index)
        self.assertEqual({name: str(v) for name, v in result.items()}, {"app": "2.0", "lib-a": "1.3", "util": "2.5"})
        self.assertEqual(list(result), ["app", "lib-a", "util"])

    def test_diamond_conflict_backtracks(self) -> None:
        index = {
            "a": {"1.0": {"c": "<2"}, "2.0": {"c": ">=2"}},
            "b": {"1.0": {"c": "~=1.0"}},
            "c": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual({name: str(v) for name, v in result.items()}, {"a": "1.0", "b": "1.0", "c": "1.5"})

    def test_backtracks_when_dependency_conflicts_with_existing_pin(self) -> None:
        index = {
            "a": {"1.0": {}, "2.0": {}},
            "b": {"1.0": {"a": "<2"}, "2.0": {"a": "<1"}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual({name: str(v) for name, v in result.items()}, {"a": "1.0", "b": "1.0"})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": {"c": ">=2"}},
            "b": {"1.0": {"c": "<2"}},
            "c": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"a": "", "b": ""}, index)
        message = str(ctx.exception)
        self.assertIn("no version of c satisfies", message)
        self.assertIn(">=2 (required by a 1.0)", message)
        self.assertIn("<2 (required by b 1.0)", message)
        self.assertIn("available: 2.0, 1.0", message)
        self.assertEqual([conflict.package for conflict in ctx.exception.conflicts], ["c"])

    def test_missing_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"ghost": ">=1"}, {})
        self.assertIn("no version of ghost satisfies >=1 (required by <root>); available: none", str(ctx.exception))

    def test_resolution_is_deterministic(self) -> None:
        index = {
            "z": {"1.0": {"m": ">=1"}},
            "m": {"1.0": {}, "1.1": {}},
            "a": {"0.1": {"m": "<=1.1"}},
        }
        first = resolve({"z": "", "a": ""}, index)
        second = resolve({"a": "", "z": ""}, dict(reversed(list(index.items()))))
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["a", "m", "z"])


BASELINE = """\
# generated lockfile
--index-url https://pypi.org/simple
Requests==2.31.0 \\
    --hash=sha256:aaaa \\
    --hash=sha256:bbbb
idna==3.6 --hash=sha256:cccc
urllib3==2.0.7
certifi==2023.11.17  # pinned by security
six==1.16.0
"""

CURRENT = """\
requests==2.31.0 --hash=sha256:aaaa --hash=sha256:dddd
idna==3.6 --hash=sha256:cccc
urllib3==1.26.18
certifi==2024.2.2
charset-normalizer[unicode]==3.3.2 ; python_version >= "3.8"
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        pins = parse_lockfile(BASELINE)
        self.assertEqual(sorted(pins), ["certifi", "idna", "requests", "six", "urllib3"])
        self.assertEqual(pins["requests"], LockedPin("requests", "2.31.0", frozenset({"sha256:aaaa", "sha256:bbbb"})))
        self.assertEqual(pins["certifi"].version, "2023.11.17")
        self.assertEqual(pins["six"].hashes, frozenset())

    def test_extras_and_markers(self) -> None:
        pins = parse_lockfile(CURRENT)
        self.assertEqual(pins["charset-normalizer"].version, "3.3.2")

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 2"):
            parse_lockfile("idna==3.6\nrequests>=2\n")

    def test_rejects_duplicate_pin(self) -> None:
        with self.assertRaisesRegex(LockfileError, "duplicate pin for my-pkg"):
            parse_lockfile("My_Pkg==1.0\nmy.pkg==1.1\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(BASELINE), parse_lockfile(CURRENT))

    def test_classifies_every_kind(self) -> None:
        self.assertEqual(
            list(self.report.entries),
            [
                DriftEntry("certifi", "upgraded", "2023.11.17", "2024.2.2"),
                DriftEntry("charset-normalizer", "added", None, "3.3.2"),
                DriftEntry("requests", "hash-mismatch", "2.31.0", "2.31.0"),
                DriftEntry("six", "removed", "1.16.0", None),
                DriftEntry("urllib3", "downgraded", "2.0.7", "1.26.18"),
            ],
        )

    def test_hash_mismatch_requires_hashes_on_both_sides(self) -> None:
        baseline = {"pkg": LockedPin("pkg", "1.0", frozenset({"sha256:aaaa"}))}
        self.assertFalse(detect_drift(baseline, {"pkg": LockedPin("pkg", "1.0")}).has_drift)
        same = {"pkg": LockedPin("pkg", "1.0.0", frozenset({"sha256:aaaa"}))}
        self.assertFalse(detect_drift(baseline, same).has_drift)
        changed = {"pkg": LockedPin("pkg", "1.0", frozenset({"sha256:ffff"}))}
        self.assertEqual(detect_drift(baseline, changed).entries[0].kind, "hash-mismatch")

    def test_version_ordering_uses_pep440(self) -> None:
        baseline = {"pkg": LockedPin("pkg", "1.0rc1")}
        current = {"pkg": LockedPin("pkg", "1.0")}
        self.assertEqual(detect_drift(baseline, current).entries[0].kind, "upgraded")
        self.assertEqual(detect_drift(current, baseline).entries[0].kind, "downgraded")


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(BASELINE), parse_lockfile(CURRENT))

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "Summary: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch\n"
            "\n"
            "| Package | Change | Baseline | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| certifi | upgraded | 2023.11.17 | 2024.2.2 |\n"
            "| charset-normalizer | added | - | 3.3.2 |\n"
            "| requests | hash-mismatch | 2.31.0 | 2.31.0 |\n"
            "| six | removed | 1.16.0 | - |\n"
            "| urllib3 | downgraded | 2.0.7 | 1.26.18 |\n",
        )

    def test_markdown_without_drift(self) -> None:
        report = detect_drift(parse_lockfile("a==1\n"), parse_lockfile("a==1.0\n"))
        self.assertEqual(render_markdown(report), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_report(self) -> None:
        rendered = render_json(self.report)
        payload = json.loads(rendered)
        self.assertTrue(payload["has_drift"])
        self.assertEqual(
            payload["counts"],
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash-mismatch": 1},
        )
        self.assertEqual(
            [entry["name"] for entry in payload["entries"]],
            ["certifi", "charset-normalizer", "requests", "six", "urllib3"],
        )
        self.assertEqual(
            payload["entries"][4],
            {"name": "urllib3", "kind": "downgraded", "baseline_version": "2.0.7", "current_version": "1.26.18"},
        )
        self.assertTrue(rendered.endswith("}\n"))

    def test_rendering_is_deterministic(self) -> None:
        reversed_report = detect_drift(
            dict(reversed(list(parse_lockfile(BASELINE).items()))),
            dict(reversed(list(parse_lockfile(CURRENT).items()))),
        )
        self.assertEqual(render_json(reversed_report), render_json(self.report))
        self.assertEqual(render_markdown(reversed_report), render_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
