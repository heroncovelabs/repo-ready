import json
import unittest

from repo_ready.lockfile_reconciler_l23_b01 import (
    DriftKind,
    LockfileError,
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
    VersionError,
    resolve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64
HASH_C = "sha256:" + "c" * 64


def allows(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).allows(Version.parse(version))


class TestVersion(unittest.TestCase):
    def test_parse_normalises_spellings(self) -> None:
        self.assertEqual(str(Version.parse("v1.0-ALPHA1")), "1.0a1")
        self.assertEqual(str(Version.parse("1.0-2")), "1.0.post2")
        self.assertEqual(str(Version.parse("1!2.0rev3.dev4+Ubuntu-1")), "1!2.0.post3.dev4+ubuntu.1")
        self.assertEqual(str(Version.parse("1.0c1")), "1.0rc1")

    def test_invalid_version_raises(self) -> None:
        for text in ("", "abc", "1.0+", "1..0"):
            with self.assertRaises(VersionError):
                Version.parse(text)

    def test_ordering_follows_pep440(self) -> None:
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
            "1!0.1",
        ]
        versions = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1")), hash(Version.parse("1.0.0")))


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        self.assertTrue(allows("==1.2", "1.2.0"))
        self.assertTrue(allows("==1.2", "1.2+local"))
        self.assertFalse(allows("==1.2+other", "1.2+local"))
        self.assertTrue(allows("!=1.2", "1.3"))
        self.assertFalse(allows("!=1.2", "1.2"))
        self.assertTrue(allows(">=1.2", "1.2"))
        self.assertTrue(allows("<=1.2", "1.2"))
        self.assertFalse(allows(">1.2", "1.2"))
        self.assertTrue(allows(">1.2", "1.2.1"))
        self.assertFalse(allows("<1.2", "1.2"))
        self.assertTrue(allows("<1.2", "1.1.9"))

    def test_exclusive_bounds_skip_pre_and_post_releases_of_bound(self) -> None:
        self.assertFalse(allows(">1.7", "1.7.post1"))
        self.assertTrue(allows(">1.7.post1", "1.7.post2"))
        self.assertFalse(allows("<1.7", "1.7rc1"))
        self.assertTrue(allows("<1.7rc2", "1.7rc1"))

    def test_wildcards(self) -> None:
        self.assertTrue(allows("==1.2.*", "1.2.7"))
        self.assertTrue(allows("==1.0.*", "1"))
        self.assertFalse(allows("==1.2.*", "1.3"))
        self.assertTrue(allows("!=1.2.*", "1.3"))

    def test_compatible_release(self) -> None:
        self.assertTrue(allows("~=2.2", "2.2"))
        self.assertTrue(allows("~=2.2", "2.9"))
        self.assertFalse(allows("~=2.2", "3.0"))
        self.assertFalse(allows("~=2.2", "2.1"))
        self.assertTrue(allows("~=1.4.5", "1.4.9"))
        self.assertFalse(allows("~=1.4.5", "1.5.0"))
        self.assertFalse(allows("~=1.4.5", "1.4.4"))
        self.assertTrue(allows("~=2.2.post3", "2.2.post4"))

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(VersionError):
            Specifier.parse("~=1")

    def test_invalid_specifiers(self) -> None:
        for text in (">=1.*", "=>1.0", "1.0"):
            with self.assertRaises(VersionError):
                Specifier.parse(text)

    def test_set_is_conjunction_and_round_trips(self) -> None:
        specs = SpecifierSet.parse(">= 1.0, < 2.0 ,!=1.5")
        self.assertEqual(str(specs), ">=1.0,<2.0,!=1.5")
        self.assertTrue(specs.allows(Version.parse("1.4")))
        self.assertFalse(specs.allows(Version.parse("1.5")))
        self.assertTrue(SpecifierSet.parse("").allows(Version.parse("0.1")))


class TestResolver(unittest.TestCase):
    def test_selects_highest_compatible_transitive_versions(self) -> None:
        index = {
            "app": {"1.0": {"lib": "~=2.1"}, "2.0": {"lib": ">=3"}},
            "lib": {"2.0": {}, "2.1": {"util": "<1.5"}, "2.4": {"util": "<1.5"}, "3.0": {}},
            "util": {"1.0": {}, "1.4": {}, "1.5": {}},
        }
        pins = resolve({"app": "<2"}, index)
        self.assertEqual(
            {name: str(version) for name, version in pins.items()},
            {"app": "1.0", "lib": "2.4", "util": "1.4"},
        )
        self.assertEqual(list(pins), ["app", "lib", "util"])

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "a": {"1.0": {"c": "<2"}, "2.0": {"c": ">=2"}},
            "b": {"1.0": {"c": "<2"}},
            "c": {"1.0": {}, "1.9": {}, "2.0": {}},
        }
        pins = resolve({"a": "", "b": ""}, index)
        self.assertEqual(
            {name: str(version) for name, version in pins.items()},
            {"a": "1.0", "b": "1.0", "c": "1.9"},
        )

    def test_backtracks_when_dependency_already_pinned(self) -> None:
        index = {
            "a": {"1.0": {}, "2.0": {}},
            "b": {"1.0": {"a": "<2"}, "2.0": {"a": ">=3"}},
        }
        pins = resolve({"a": "", "b": ""}, index)
        self.assertEqual({n: str(v) for n, v in pins.items()}, {"a": "1.0", "b": "1.0"})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": {"c": ">=2"}},
            "b": {"1.0": {"c": "<2"}},
            "c": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as caught:
            resolve({"a": "", "b": ""}, index)
        self.assertEqual(caught.exception.conflict.package, "c")
        self.assertEqual(
            str(caught.exception),
            "no version of c satisfies every constraint:\n"
            "  - c>=2 (required by a 1.0)\n"
            "  - c<2 (required by b 1.0)\n"
            "  available versions: 2.0, 1.0",
        )

    def test_conflict_with_pinned_package_is_explained(self) -> None:
        index = {"a": {"1.0": {}}, "b": {"1.0": {"a": ">=2"}}}
        with self.assertRaises(ResolutionError) as caught:
            resolve({"a": "", "b": ""}, index)
        self.assertIn("a is already pinned to 1.0", str(caught.exception))
        self.assertIn("a>=2 (required by b 1.0)", str(caught.exception))

    def test_missing_package_is_explained(self) -> None:
        with self.assertRaises(ResolutionError) as caught:
            resolve({"app": ""}, {"app": {"1.0": {"Ghost_Pkg": ">=1"}}})
        self.assertIn("ghost-pkg has no versions in the index", str(caught.exception))
        self.assertIn("available versions: none", str(caught.exception))

    def test_prereleases_need_opt_in(self) -> None:
        index = {"lib": {"1.0": {}, "2.0rc1": {}}}
        self.assertEqual(str(resolve({"lib": ""}, index)["lib"]), "1.0")
        self.assertEqual(str(resolve({"lib": ">=2.0rc1"}, index)["lib"]), "2.0rc1")
        self.assertEqual(str(resolve({"lib": ""}, index, allow_prereleases=True)["lib"]), "2.0rc1")


class TestLockfileParser(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        text = (
            "# header comment\n"
            "--index-url https://example.invalid/simple\n"
            "\n"
            f"Foo_Bar[extra]==1.0.0 ; python_version >= '3.11' --hash={HASH_A}\n"
            "baz==2.1 \\\n"
            f"    --hash={HASH_B} \\\n"
            f"    --hash={HASH_C}  # trailing comment\n"
        )
        pins = parse_lockfile(text)
        self.assertEqual(sorted(pins), ["baz", "foo-bar"])
        self.assertEqual(pins["foo-bar"].version, Version.parse("1.0"))
        self.assertEqual(pins["foo-bar"].hashes, frozenset({HASH_A}))
        self.assertEqual(pins["baz"].hashes, frozenset({HASH_B, HASH_C}))

    def test_rejects_non_exact_pins_with_line_number(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 2"):
            parse_lockfile("ok==1.0\nloose>=1.0\n")

    def test_rejects_duplicates_and_bad_versions(self) -> None:
        with self.assertRaisesRegex(LockfileError, "duplicate pin for foo"):
            parse_lockfile("foo==1.0\nFOO==1.1\n")
        with self.assertRaisesRegex(LockfileError, "line 1: invalid version"):
            parse_lockfile("foo==not-a-version\n")


LOCKED = (
    f"alpha==1.0 --hash={HASH_A}\n"
    f"beta==2.0 --hash={HASH_A}\n"
    "gamma==3.0\n"
    f"delta==1.5 --hash={HASH_A}\n"
    "same==1.0\n"
)
CURRENT = (
    f"alpha==1.0 --hash={HASH_B}\n"
    f"beta==2.1 --hash={HASH_B}\n"
    f"delta==1.4 --hash={HASH_A}\n"
    "epsilon==0.1\n"
    "same==1.0.0\n"
)


class TestDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(LOCKED), parse_lockfile(CURRENT))

    def test_classifies_every_kind_sorted_by_name(self) -> None:
        self.assertEqual(
            [(entry.name, entry.kind) for entry in self.report.entries],
            [
                ("alpha", DriftKind.HASH_MISMATCH),
                ("beta", DriftKind.UPGRADED),
                ("delta", DriftKind.DOWNGRADED),
                ("epsilon", DriftKind.ADDED),
                ("gamma", DriftKind.REMOVED),
            ],
        )

    def test_hash_mismatch_requires_hashes_on_both_sides(self) -> None:
        unhashed = detect_drift(
            parse_lockfile(f"pkg==1.0 --hash={HASH_A}\n"), parse_lockfile("pkg==1.0\n")
        )
        self.assertFalse(unhashed.has_drift)
        superset = detect_drift(
            parse_lockfile(f"pkg==1.0 --hash={HASH_A}\n"),
            parse_lockfile(f"pkg==1.0 --hash={HASH_A} --hash={HASH_B}\n"),
        )
        self.assertEqual([e.kind for e in superset.entries], [DriftKind.HASH_MISMATCH])

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "| Package | Change | Locked | Current | Details |\n"
            "| --- | --- | --- | --- | --- |\n"
            f"| alpha | hash-mismatch | 1.0 | 1.0 | expected {HASH_A}; got {HASH_B} |\n"
            "| beta | upgraded | 2.0 | 2.1 |  |\n"
            "| delta | downgraded | 1.5 | 1.4 |  |\n"
            "| epsilon | added | - | 0.1 |  |\n"
            "| gamma | removed | 3.0 | - |  |\n"
            "\n"
            "Summary: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch\n",
        )

    def test_markdown_without_drift(self) -> None:
        report = detect_drift(parse_lockfile("a==1.0\n"), parse_lockfile("a==1.0\n"))
        self.assertEqual(render_markdown(report), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_report(self) -> None:
        rendered = render_json(self.report)
        payload = json.loads(rendered)
        self.assertEqual(
            payload["summary"],
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash-mismatch": 1},
        )
        self.assertEqual([e["name"] for e in payload["entries"]], ["alpha", "beta", "delta", "epsilon", "gamma"])
        self.assertEqual(
            payload["entries"][0],
            {
                "name": "alpha",
                "change": "hash-mismatch",
                "locked": {"version": "1.0", "hashes": [HASH_A]},
                "current": {"version": "1.0", "hashes": [HASH_B]},
            },
        )
        self.assertIsNone(payload["entries"][3]["locked"])
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_reports_are_independent_of_input_order(self) -> None:
        locked = parse_lockfile(LOCKED)
        current = parse_lockfile(CURRENT)
        shuffled = detect_drift(dict(reversed(locked.items())), dict(reversed(current.items())))
        self.assertEqual(render_markdown(shuffled), render_markdown(self.report))
        self.assertEqual(render_json(shuffled), render_json(self.report))


if __name__ == "__main__":
    unittest.main()
