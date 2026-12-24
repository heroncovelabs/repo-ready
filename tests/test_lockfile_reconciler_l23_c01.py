import json
import unittest

from repo_ready.lockfile_reconciler_l23_c01 import (
    LockedPin,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_c01 import (
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    resolve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64
HASH_C = "sha256:" + "c" * 64


def v(text: str) -> Version:
    return Version.parse(text)


def matches(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(v(version))


class TestVersion(unittest.TestCase):
    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev0",
            "1.0a1",
            "1.0a2.dev1",
            "1.0a2",
            "1.0b1",
            "1.0rc1",
            "1.0",
            "1.0+local.1",
            "1.0.post1.dev0",
            "1.0.post1",
            "1.1",
            "1!0.1",
        ]
        self.assertEqual(sorted(ordered, key=v), ordered)

    def test_normalisation_and_equality(self) -> None:
        self.assertEqual(v("1.0"), v("1.0.0"))
        self.assertEqual(hash(v("1.0")), hash(v("1.0.0")))
        self.assertEqual(str(v("V1.0-ALPHA.2")), "1.0a2")
        self.assertEqual(str(v("1.0-3")), "1.0.post3")
        self.assertEqual(str(v("2!1.0c1.dev4+Ubuntu-1")), "2!1.0rc1.dev4+ubuntu.1")

    def test_invalid_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            v("not-a-version")


class TestSpecifiers(unittest.TestCase):
    def test_basic_operators(self) -> None:
        self.assertTrue(matches("==1.2", "1.2.0"))
        self.assertFalse(matches("!=1.2", "1.2"))
        self.assertTrue(matches(">=1.2,<2", "1.9"))
        self.assertFalse(matches(">=1.2,<2", "2.0"))
        self.assertTrue(matches("<=1.2", "1.2"))
        self.assertTrue(matches(">1.2", "1.3"))
        self.assertFalse(matches(">1.2", "1.2"))

    def test_compatible_release_three_segments(self) -> None:
        self.assertTrue(matches("~=1.4.5", "1.4.5"))
        self.assertTrue(matches("~=1.4.5", "1.4.9"))
        self.assertFalse(matches("~=1.4.5", "1.4.4"))
        self.assertFalse(matches("~=1.4.5", "1.5.0"))

    def test_compatible_release_two_segments(self) -> None:
        self.assertTrue(matches("~=2.2", "2.9"))
        self.assertFalse(matches("~=2.2", "2.1"))
        self.assertFalse(matches("~=2.2", "3.0"))

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(ValueError):
            Specifier.parse("~=1")

    def test_wildcards(self) -> None:
        self.assertTrue(matches("==1.4.*", "1.4.7"))
        self.assertFalse(matches("==1.4.*", "1.5"))
        self.assertFalse(matches("!=1.4.*", "1.4.0"))
        with self.assertRaises(ValueError):
            Specifier.parse(">=1.4.*")

    def test_exclusive_bounds_skip_pre_and_post_releases_of_bound(self) -> None:
        self.assertFalse(Specifier.parse("<2.0").contains(v("2.0rc1")))
        self.assertFalse(Specifier.parse(">2.0").contains(v("2.0.post1")))
        self.assertTrue(Specifier.parse(">2.0").contains(v("2.0.1")))

    def test_prereleases_only_when_requested(self) -> None:
        self.assertFalse(matches(">=1.0", "2.0b1"))
        self.assertTrue(matches(">=1.0b1", "2.0b1"))

    def test_local_versions(self) -> None:
        self.assertTrue(matches("==1.0", "1.0+abc"))
        self.assertFalse(matches("==1.0+abc", "1.0"))


class TestResolve(unittest.TestCase):
    def test_selects_highest_transitive_versions(self) -> None:
        index = {
            "app": {"1.0": {"lib": "~=1.2"}, "2.0": {"lib": ">=2"}},
            "lib": {"1.2": {}, "1.9": {"util": "<3"}, "2.0": {}},
            "util": {"2.5": {}, "3.0": {}},
        }
        self.assertEqual(resolve({"app": "<2"}, index), {"app": v("1.0"), "lib": v("1.9"), "util": v("2.5")})

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "a": {"1.0": {"c": "==1.0"}, "2.0": {"c": "==2.0"}},
            "b": {"1.0": {"c": "<2"}},
            "c": {"1.0": {}, "2.0": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(result, {"a": v("1.0"), "b": v("1.0"), "c": v("1.0")})

    def test_backtracks_when_dependency_conflicts_with_existing_pin(self) -> None:
        index = {
            "a": {"1.0": {}, "2.0": {}},
            "z": {"1.0": {"a": "<2"}, "2.0": {"a": ">=3"}},
        }
        self.assertEqual(resolve({"a": "", "z": ""}, index), {"a": v("1.0"), "z": v("1.0")})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": {"c": ">=2"}},
            "b": {"1.0": {"c": "<2"}},
            "c": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"a": "", "b": ""}, index)
        conflict = ctx.exception.conflict
        self.assertEqual(conflict.package, "c")
        self.assertEqual(
            str(ctx.exception),
            "no version of 'c' satisfies all requirements:\n"
            "  - a==1.0 requires c>=2\n"
            "  - b==1.0 requires c<2\n"
            "  available versions: 1.0, 2.0",
        )

    def test_missing_package_reported(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"Ghost_Pkg": ""}, {})
        self.assertIn("'ghost-pkg'", str(ctx.exception))
        self.assertIn("<root> requires ghost-pkg (any version)", str(ctx.exception))
        self.assertIn("available versions: none", str(ctx.exception))

    def test_cyclic_dependencies_resolve(self) -> None:
        index = {"a": {"1.0": {"b": ">=1"}}, "b": {"1.0": {"a": "==1.0"}}}
        self.assertEqual(resolve({"a": ""}, index), {"a": v("1.0"), "b": v("1.0")})


LOCK_BASELINE = f"""\
# baseline lock
alpha==1.0.0 --hash={HASH_A}
beta==2.0 \\
    --hash={HASH_B}
gamma==3.1 --hash={HASH_C}
delta==1.5
--index-url https://example.invalid/simple
"""

LOCK_CURRENT = f"""\
Alpha==1.0 --hash={HASH_A}
beta==2.0 --hash={HASH_C}
gamma==3.0 --hash={HASH_C}
epsilon[extra]==0.9 ; python_version >= "3.11"
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        pins = parse_lockfile(LOCK_BASELINE)
        self.assertEqual(sorted(pins), ["alpha", "beta", "delta", "gamma"])
        self.assertEqual(pins["beta"], LockedPin("beta", v("2.0"), frozenset({HASH_B})))
        self.assertEqual(pins["delta"].hashes, frozenset())

    def test_extras_and_markers(self) -> None:
        pins = parse_lockfile(LOCK_CURRENT)
        self.assertEqual(pins["epsilon"].version, v("0.9"))

    def test_rejects_unpinned_and_duplicate_entries(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_lockfile("a==1\nb>=2\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_lockfile("a==1\nA==2\n")


class TestDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(LOCK_BASELINE), parse_lockfile(LOCK_CURRENT))

    def test_classifies_changes_sorted_by_name(self) -> None:
        kinds = [(change.name, change.kind) for change in self.report.changes]
        self.assertEqual(
            kinds,
            [("beta", "hash_mismatch"), ("delta", "removed"), ("epsilon", "added"), ("gamma", "downgraded")],
        )

    def test_hash_mismatch_detection(self) -> None:
        old = {"pkg": LockedPin("pkg", v("1.0"), frozenset({HASH_A}))}
        new = {"pkg": LockedPin("pkg", v("1.0"), frozenset({HASH_A, HASH_B}))}
        self.assertEqual([c.kind for c in detect_drift(old, new).changes], ["hash_mismatch"])
        self.assertFalse(detect_drift(old, old).has_drift)

    def test_upgrade_is_not_reported_as_hash_mismatch(self) -> None:
        old = {"pkg": LockedPin("pkg", v("1.0"), frozenset({HASH_A}))}
        new = {"pkg": LockedPin("pkg", v("1.1"), frozenset({HASH_B}))}
        self.assertEqual([c.kind for c in detect_drift(old, new).changes], ["upgraded"])

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "Summary: added: 1, removed: 1, upgraded: 0, downgraded: 1, hash_mismatch: 1\n"
            "\n"
            "| Package | Change | Locked | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| beta | hash_mismatch | 2.0 | 2.0 |\n"
            "| delta | removed | 1.5 | - |\n"
            "| epsilon | added | - | 0.9 |\n"
            "| gamma | downgraded | 3.1 | 3.0 |\n",
        )

    def test_markdown_without_drift(self) -> None:
        report = detect_drift({}, {})
        self.assertEqual(render_markdown(report), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_report_is_deterministic(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(self.report))
        payload = json.loads(rendered)
        self.assertTrue(payload["has_drift"])
        self.assertEqual([c["name"] for c in payload["changes"]], ["beta", "delta", "epsilon", "gamma"])
        self.assertEqual(
            payload["changes"][0],
            {
                "kind": "hash_mismatch",
                "name": "beta",
                "new_hashes": [HASH_C],
                "new_version": "2.0",
                "old_hashes": [HASH_B],
                "old_version": "2.0",
            },
        )
        self.assertEqual(payload["summary"]["downgraded"], 1)
        self.assertEqual(rendered.splitlines()[1], '  "changes": [')


if __name__ == "__main__":
    unittest.main()
