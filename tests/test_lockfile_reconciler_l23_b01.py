import json
import unittest

from repo_ready.lockfile_reconciler_l23_b01 import (
    DriftReport,
    LockfileError,
    PinDrift,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    resolve,
)


def satisfies(specifier: str, version: str) -> bool:
    return SpecifierSet.parse(specifier).contains(Version.parse(version))


def pinned(result: dict[str, Version]) -> dict[str, str]:
    return {name: str(version) for name, version in result.items()}


class TestVersion(unittest.TestCase):
    def test_parse_normalises_spellings(self) -> None:
        self.assertEqual(str(Version.parse("v1.0-ALPHA.2")), "1.0a2")
        self.assertEqual(str(Version.parse("1!2.0.post3.dev4+ubuntu-1")), "1!2.0.post3.dev4+ubuntu.1")
        self.assertEqual(str(Version.parse("1.0-1")), "1.0.post1")
        self.assertEqual(str(Version.parse("2.0c1")), "2.0rc1")

    def test_invalid_version_raises(self) -> None:
        for text in ("", "abc", "1.0.x", "1..0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Version.parse(text)

    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev0",
            "1.0a1.dev1",
            "1.0a1",
            "1.0b2",
            "1.0rc1",
            "1.0",
            "1.0+local.1",
            "1.0.post1.dev0",
            "1.0.post1",
            "1.1",
            "1.10",
            "1!0.1",
        ]
        versions = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1.0")), hash(Version.parse("1.0.0")))


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        cases = [
            ("==1.2", "1.2.0", True),
            ("==1.2", "1.2.1", False),
            ("==1.2", "1.2+local", True),
            ("==1.2.*", "1.2.9", True),
            ("==1.2.*", "1.3", False),
            ("!=1.2", "1.2", False),
            ("!=1.2", "1.3", True),
            ("!=1.*", "1.9", False),
            (">=1.2", "1.2", True),
            (">=1.2", "1.1.9", False),
            ("<=1.2", "1.2", True),
            ("<=1.2", "1.2.1", False),
            (">1.2", "1.2", False),
            (">1.2", "1.2.1", True),
            (">1.2", "1.2.post1", False),
            ("<1.2", "1.1.9", True),
            ("<1.2", "1.2a1", False),
            ("<1.2rc1", "1.2a1", True),
        ]
        for specifier, version, expected in cases:
            with self.subTest(specifier=specifier, version=version):
                self.assertIs(satisfies(specifier, version), expected)

    def test_compatible_release_two_segments(self) -> None:
        self.assertTrue(satisfies("~=2.2", "2.2"))
        self.assertTrue(satisfies("~=2.2", "2.9.1"))
        self.assertFalse(satisfies("~=2.2", "2.1"))
        self.assertFalse(satisfies("~=2.2", "3.0"))

    def test_compatible_release_three_segments(self) -> None:
        self.assertTrue(satisfies("~=1.4.5", "1.4.5"))
        self.assertTrue(satisfies("~=1.4.5", "1.4.99"))
        self.assertFalse(satisfies("~=1.4.5", "1.4.4"))
        self.assertFalse(satisfies("~=1.4.5", "1.5.0"))

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(ValueError):
            Specifier.parse("~=1")

    def test_specifier_set_is_conjunction(self) -> None:
        self.assertTrue(satisfies(">=1.0, <2.0, !=1.5", "1.4"))
        self.assertFalse(satisfies(">=1.0, <2.0, !=1.5", "1.5"))
        self.assertTrue(satisfies("", "0.0.1"))

    def test_invalid_specifiers(self) -> None:
        for text in ("1.0", ">=1.*", "=>1.0", "~=x"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Specifier.parse(text)


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitive_versions(self) -> None:
        index = {
            "app": {"1.0": {"lib": "~=2.1", "Util_Pkg": ">=1.0"}},
            "lib": {"2.0": {}, "2.1": {"util-pkg": "<1.5"}, "2.4": {"util-pkg": "<1.5"}, "3.0": {}},
            "util-pkg": {"1.0": {}, "1.4": {}, "1.6": {}},
        }
        result = resolve({"app": ""}, index)
        self.assertEqual(pinned(result), {"app": "1.0", "lib": "2.4", "util-pkg": "1.4"})
        self.assertEqual(list(result), sorted(result))

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "a": {"1.0": {"shared": "<2"}, "2.0": {"shared": ">=2"}},
            "b": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(pinned(result), {"a": "1.0", "b": "1.0", "shared": "1.5"})

    def test_backtracks_when_dependency_clashes_with_selected_pin(self) -> None:
        index = {
            "alpha": {"1.0": {}, "2.0": {}},
            "zeta": {"1.0": {"alpha": "<2"}, "2.0": {"alpha": ">=3"}},
        }
        result = resolve({"alpha": "", "zeta": ""}, index)
        self.assertEqual(pinned(result), {"alpha": "1.0", "zeta": "1.0"})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": {"shared": ">=2"}},
            "b": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as caught:
            resolve({"a": "", "b": ""}, index)
        message = str(caught.exception)
        self.assertIn("shared: no version satisfies", message)
        self.assertIn(">=2 (required by a 1.0)", message)
        self.assertIn("<2 (required by b 1.0)", message)
        self.assertIn("available: 1.0, 2.0", message)
        self.assertEqual([conflict.package for conflict in caught.exception.conflicts], ["shared"])

    def test_missing_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionError) as caught:
            resolve({"ghost": ">=1"}, {})
        self.assertIn("ghost: package is not in the index; wanted >=1 (required by root)", str(caught.exception))

    def test_resolution_is_deterministic(self) -> None:
        index = {
            "x": {"1.0": {"y": ""}, "1.1": {"y": "<2"}},
            "y": {"1.0": {}, "2.0": {}, "1.9": {}},
        }
        results = {tuple(pinned(resolve({"x": ""}, index)).items()) for _ in range(5)}
        self.assertEqual(results, {(("x", "1.1"), ("y", "1.9"))})


OLD_LOCK = """\
# generated by pip-compile
--index-url https://pypi.org/simple

Requests==2.31.0 \\
    --hash=sha256:aaaa \\
    --hash=sha256:bbbb
urllib3==2.0.7 --hash=sha256:cccc
six==1.16.0  # via something
idna==3.4 ; python_version >= "3.8"
certifi==2023.7.22 --hash=sha256:dddd
"""

NEW_LOCK = """\
requests==2.31 \\
    --hash=sha256:bbbb \\
    --hash=sha256:aaaa
urllib3==1.26.18 --hash=sha256:eeee
idna==3.6
certifi==2023.7.22 --hash=sha256:ffff
charset_normalizer[unicode]==3.3.2
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_markers(self) -> None:
        pins = parse_lockfile(OLD_LOCK)
        self.assertEqual(list(pins), ["certifi", "idna", "requests", "six", "urllib3"])
        self.assertEqual(str(pins["requests"].version), "2.31.0")
        self.assertEqual(pins["requests"].hashes, ("sha256:aaaa", "sha256:bbbb"))
        self.assertEqual(pins["six"].hashes, ())
        self.assertEqual(str(pins["idna"].version), "3.4")

    def test_normalises_names_and_extras(self) -> None:
        pins = parse_lockfile(NEW_LOCK)
        self.assertIn("charset-normalizer", pins)

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 2: expected an exact"):
            parse_lockfile("six==1.0\nrequests>=2\n")

    def test_rejects_duplicates_and_orphan_hashes(self) -> None:
        with self.assertRaisesRegex(LockfileError, "duplicate pin for 'six'"):
            parse_lockfile("six==1.0\nSix==1.1\n")
        with self.assertRaisesRegex(LockfileError, "--hash without a requirement"):
            parse_lockfile("--hash=sha256:aaaa\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(OLD_LOCK), parse_lockfile(NEW_LOCK))

    def test_classifies_every_kind(self) -> None:
        kinds = {change.name: change.kind for change in self.report.changes}
        self.assertEqual(
            kinds,
            {
                "certifi": "hash_mismatch",
                "charset-normalizer": "added",
                "idna": "upgraded",
                "six": "removed",
                "urllib3": "downgraded",
            },
        )
        self.assertEqual([change.name for change in self.report.changes], sorted(kinds))

    def test_hash_mismatch_records_both_hash_sets(self) -> None:
        certifi = next(change for change in self.report.changes if change.name == "certifi")
        self.assertEqual(certifi.old_hashes, ("sha256:dddd",))
        self.assertEqual(certifi.new_hashes, ("sha256:ffff",))
        self.assertEqual((certifi.old_version, certifi.new_version), ("2023.7.22", "2023.7.22"))

    def test_reordered_hashes_and_equivalent_versions_are_not_drift(self) -> None:
        self.assertNotIn("requests", {change.name for change in self.report.changes})

    def test_missing_hashes_on_one_side_are_not_a_mismatch(self) -> None:
        report = detect_drift(parse_lockfile("six==1.0 --hash=sha256:aaaa\n"), parse_lockfile("six==1.0\n"))
        self.assertFalse(report.has_drift)

    def test_summary_counts(self) -> None:
        self.assertEqual(
            self.report.summary(),
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash_mismatch": 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(OLD_LOCK), parse_lockfile(NEW_LOCK))

    def test_markdown_table_sorted_by_name(self) -> None:
        expected = (
            "# Lockfile drift report\n"
            "\n"
            "| Package | Change | Old | New |\n"
            "| --- | --- | --- | --- |\n"
            "| certifi | hash_mismatch | 2023.7.22 | 2023.7.22 |\n"
            "| charset-normalizer | added | - | 3.3.2 |\n"
            "| idna | upgraded | 3.4 | 3.6 |\n"
            "| six | removed | 1.16.0 | - |\n"
            "| urllib3 | downgraded | 2.0.7 | 1.26.18 |\n"
            "\n"
            "Summary: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash_mismatch.\n"
        )
        self.assertEqual(render_markdown(self.report), expected)

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(render_markdown(DriftReport(())), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(self.report))
        payload = json.loads(rendered)
        self.assertEqual(
            [change["name"] for change in payload["changes"]],
            ["certifi", "charset-normalizer", "idna", "six", "urllib3"],
        )
        self.assertEqual(payload["summary"]["hash_mismatch"], 1)
        self.assertEqual(
            payload["changes"][0],
            {
                "kind": "hash_mismatch",
                "name": "certifi",
                "new_hashes": ["sha256:ffff"],
                "new_version": "2023.7.22",
                "old_hashes": ["sha256:dddd"],
                "old_version": "2023.7.22",
            },
        )
        self.assertTrue(rendered.endswith("}\n"))

    def test_json_round_trips_pin_drift(self) -> None:
        drift = PinDrift("pkg", "added", None, "1.0")
        payload = json.loads(render_json(DriftReport((drift,))))
        self.assertEqual(payload["changes"], [drift.to_dict()])


if __name__ == "__main__":
    unittest.main()
