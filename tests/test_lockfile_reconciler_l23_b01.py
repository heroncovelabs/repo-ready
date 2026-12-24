import json
import unittest

from repo_ready.lockfile_reconciler_l23_b01 import (
    DriftReport,
    LockedPin,
    PinChange,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    ResolutionConflict,
    Specifier,
    SpecifierSet,
    Version,
    resolve,
)

SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64
SHA_C = "sha256:" + "c" * 64


def matches(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(Version.parse(version))


class TestVersion(unittest.TestCase):
    def test_parse_components(self) -> None:
        version = Version.parse("1!2.3.4rc5.post6.dev7+ubuntu.1")
        self.assertEqual(version.epoch, 1)
        self.assertEqual(version.release, (2, 3, 4))
        self.assertEqual(version.pre, ("rc", 5))
        self.assertEqual(version.post, 6)
        self.assertEqual(version.dev, 7)
        self.assertEqual(version.local, ("ubuntu", 1))

    def test_normalises_aliases(self) -> None:
        self.assertEqual(str(Version.parse("1.0-alpha-1")), "1.0a1")
        self.assertEqual(str(Version.parse("v1.0.preview2")), "1.0rc2")
        self.assertEqual(str(Version.parse("1.0-3")), "1.0.post3")

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1.0")), hash(Version.parse("1.0.0")))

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
            "1!0.1",
        ]
        parsed = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            Version.parse("not-a-version")


class TestSpecifiers(unittest.TestCase):
    def test_basic_operators(self) -> None:
        self.assertTrue(matches("==1.2", "1.2.0"))
        self.assertFalse(matches("==1.2", "1.2.1"))
        self.assertTrue(matches("!=1.2", "1.3"))
        self.assertFalse(matches("!=1.2", "1.2"))
        self.assertTrue(matches(">=1.2", "1.2"))
        self.assertTrue(matches("<=1.2", "1.2"))
        self.assertFalse(matches(">1.2", "1.2"))
        self.assertFalse(matches("<1.2", "1.2"))
        self.assertTrue(matches(">1.2", "1.2.1"))
        self.assertTrue(matches("<1.2", "1.1.9"))

    def test_conjunction(self) -> None:
        self.assertTrue(matches(">=1.0, <2.0, !=1.5", "1.4"))
        self.assertFalse(matches(">=1.0, <2.0, !=1.5", "1.5"))
        self.assertFalse(matches(">=1.0, <2.0, !=1.5", "2.0"))

    def test_wildcards(self) -> None:
        self.assertTrue(matches("==1.2.*", "1.2.9"))
        self.assertTrue(matches("==1.2.*", "1.2"))
        self.assertFalse(matches("==1.2.*", "1.3"))
        self.assertFalse(matches("!=1.2.*", "1.2.5"))

    def test_compatible_release_two_segments(self) -> None:
        self.assertTrue(matches("~=2.2", "2.2"))
        self.assertTrue(matches("~=2.2", "2.9.1"))
        self.assertFalse(matches("~=2.2", "3.0"))
        self.assertFalse(matches("~=2.2", "2.1"))

    def test_compatible_release_three_segments(self) -> None:
        self.assertTrue(matches("~=1.4.5", "1.4.5"))
        self.assertTrue(matches("~=1.4.5", "1.4.99"))
        self.assertFalse(matches("~=1.4.5", "1.5.0"))
        self.assertFalse(matches("~=1.4.5", "1.4.4"))

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(ValueError):
            Specifier.parse("~=1")

    def test_prereleases_excluded_by_default(self) -> None:
        self.assertFalse(matches(">=1.0", "2.0b1"))
        self.assertTrue(matches(">=2.0b1", "2.0b2"))
        self.assertTrue(SpecifierSet.parse(">=1.0").contains(Version.parse("2.0b1"), prereleases=True))

    def test_exclusive_bounds_skip_pre_and_post_of_target(self) -> None:
        self.assertFalse(SpecifierSet.parse("<2.0").contains(Version.parse("2.0rc1"), prereleases=True))
        self.assertFalse(matches(">2.0", "2.0.post1"))
        self.assertTrue(matches(">2.0.post1", "2.0.post2"))

    def test_local_versions(self) -> None:
        self.assertTrue(matches("==1.0", "1.0+cpu"))
        self.assertFalse(matches("==1.0+gpu", "1.0+cpu"))
        self.assertTrue(matches("<=1.0", "1.0+cpu"))

    def test_invalid_specifiers(self) -> None:
        for text in ("1.0", "=>1.0", ">=1.*", "==abc"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Specifier.parse(text)


class TestResolve(unittest.TestCase):
    def test_picks_highest_compatible_transitively(self) -> None:
        index = {
            "app": {"1.0": {"lib": ">=1.0"}},
            "lib": {"1.0": {}, "1.5": {"Core_Utils": "~=2.1"}, "2.0b1": {}},
            "core-utils": {"2.0": {}, "2.1": {}, "2.4": {}, "3.0": {}},
        }
        result = resolve({"app": ""}, index)
        self.assertEqual(
            {name: str(version) for name, version in result.items()},
            {"app": "1.0", "core-utils": "2.4", "lib": "1.5"},
        )
        self.assertEqual(list(result), sorted(result))

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "a": {"1.0": {"shared": "<2.0"}, "2.0": {"shared": ">=2.0"}},
            "b": {"1.0": {"shared": "~=1.1"}},
            "shared": {"1.0": {}, "1.1": {}, "1.3": {}, "2.0": {}, "2.5": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(str(result["a"]), "1.0")
        self.assertEqual(str(result["b"]), "1.0")
        self.assertEqual(str(result["shared"]), "1.3")

    def test_backtracks_when_already_selected_version_is_rejected(self) -> None:
        index = {
            "a": {"1.0": {"c": "==1.0"}, "2.0": {"c": "==2.0"}},
            "b": {"1.0": {"a": "<2"}},
            "c": {"1.0": {}, "2.0": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(str(result["a"]), "1.0")
        self.assertEqual(str(result["c"]), "1.0")

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": {"shared": ">=2.0"}},
            "b": {"1.0": {"shared": "<2.0"}},
            "shared": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve({"a": "", "b": ""}, index)
        explanation = ctx.exception.explanation
        self.assertIn("no version of shared satisfies", explanation)
        self.assertIn(">=2.0 (required by a 1.0)", explanation)
        self.assertIn("<2.0 (required by b 1.0)", explanation)

    def test_missing_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve({"ghost": ">=1"}, {})
        self.assertIn("'ghost' is not available", ctx.exception.explanation)
        self.assertIn("(required by <root>)", ctx.exception.explanation)

    def test_root_constraint_limits_selection(self) -> None:
        index = {"lib": {"1.0": {}, "1.9": {}, "2.0": {}}}
        self.assertEqual(str(resolve({"lib": "~=1.0"}, index)["lib"]), "1.9")


LOCK_TEXT = f"""\
# generated lock
--index-url https://example.invalid/simple
Requests==2.31.0 \\
    --hash={SHA_B} \\
    --hash={SHA_A}
urllib3[socks]==2.0.7 ; python_version >= "3.8"
six==1.16.0  # trailing comment
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        pins = parse_lockfile(LOCK_TEXT)
        self.assertEqual(list(pins), ["requests", "six", "urllib3"])
        self.assertEqual(pins["requests"], LockedPin("requests", "2.31.0", (SHA_A, SHA_B)))
        self.assertEqual(pins["urllib3"], LockedPin("urllib3", "2.0.7"))
        self.assertEqual(pins["six"].version, "1.16.0")

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_lockfile("six==1.0\nrequests>=2\n")

    def test_rejects_invalid_version(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_lockfile("six==banana\n")

    def test_rejects_duplicate_pin(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_lockfile("six==1.0\nSix==1.1\n")


def pin(name: str, version: str, *hashes: str) -> LockedPin:
    return LockedPin(name, version, tuple(sorted(hashes)))


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = {
            "alpha": pin("alpha", "1.0"),
            "beta": pin("beta", "2.0"),
            "delta": pin("delta", "1.0", SHA_A),
            "gamma": pin("gamma", "3.0"),
            "same": pin("same", "1.0", SHA_A),
        }
        self.candidate = {
            "beta": pin("beta", "2.1"),
            "delta": pin("delta", "1.0", SHA_C),
            "epsilon": pin("epsilon", "0.1"),
            "gamma": pin("gamma", "2.9"),
            "same": pin("same", "1.0.0", SHA_A),
        }

    def test_classifies_every_kind(self) -> None:
        report = detect_drift(self.baseline, self.candidate)
        self.assertEqual(
            [(change.name, change.kind) for change in report.changes],
            [
                ("alpha", "removed"),
                ("beta", "upgraded"),
                ("delta", "hash_mismatch"),
                ("epsilon", "added"),
                ("gamma", "downgraded"),
            ],
        )

    def test_hash_mismatch_records_both_hash_sets(self) -> None:
        report = detect_drift(self.baseline, self.candidate)
        delta = next(change for change in report.changes if change.name == "delta")
        self.assertEqual(delta, PinChange("delta", "hash_mismatch", "1.0", "1.0", (SHA_A,), (SHA_C,)))

    def test_hash_added_to_unhashed_pin_is_mismatch(self) -> None:
        report = detect_drift({"x": pin("x", "1.0")}, {"x": pin("x", "1.0", SHA_A)})
        self.assertEqual([change.kind for change in report.changes], ["hash_mismatch"])

    def test_hash_order_does_not_matter(self) -> None:
        old = parse_lockfile(f"x==1.0 --hash={SHA_A} --hash={SHA_B}\n")
        new = parse_lockfile(f"x==1.0 --hash={SHA_B} --hash={SHA_A}\n")
        self.assertFalse(detect_drift(old, new).has_drift)

    def test_version_change_wins_over_hash_change(self) -> None:
        report = detect_drift({"x": pin("x", "1.0", SHA_A)}, {"x": pin("x", "1.0.post1", SHA_B)})
        self.assertEqual(report.changes[0].kind, "upgraded")

    def test_identical_locks_have_no_drift(self) -> None:
        self.assertFalse(detect_drift(self.baseline, dict(self.baseline)).has_drift)

    def test_summary_counts(self) -> None:
        summary = detect_drift(self.baseline, self.candidate).summary()
        self.assertEqual(
            summary,
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash_mismatch": 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(
            {"zeta": pin("zeta", "1.0"), "mu": pin("mu", "1.0", SHA_A), "beta": pin("beta", "2.0")},
            {"zeta": pin("zeta", "0.9"), "mu": pin("mu", "1.0", SHA_B), "alpha": pin("alpha", "1.2")},
        )

    def test_markdown_layout(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "added: 1, removed: 1, upgraded: 0, downgraded: 1, hash_mismatch: 1\n"
            "\n"
            "| Package | Change | Old | New |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | added | - | 1.2 |\n"
            "| beta | removed | 2.0 | - |\n"
            "| mu | hash_mismatch | 1.0 (1 hashes) | 1.0 (1 hashes) |\n"
            "| zeta | downgraded | 1.0 | 0.9 |\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(render_markdown(DriftReport()), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_structure_and_order(self) -> None:
        payload = json.loads(render_json(self.report))
        self.assertTrue(payload["has_drift"])
        self.assertEqual([change["name"] for change in payload["changes"]], ["alpha", "beta", "mu", "zeta"])
        self.assertEqual(payload["summary"]["hash_mismatch"], 1)
        self.assertEqual(payload["changes"][2]["old_hashes"], [SHA_A])
        self.assertEqual(payload["changes"][2]["new_hashes"], [SHA_B])

    def test_json_is_deterministic(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(text, json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    unittest.main()
