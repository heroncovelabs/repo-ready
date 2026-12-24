import json
import unittest

from repo_ready.lockfile_reconciler_l23_c01 import (
    DriftReport,
    LockedPin,
    LockfileError,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_c01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionError,
    SpecifierSet,
    Version,
    resolve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64


def satisfies(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(version)


class TestVersion(unittest.TestCase):
    def test_parse_segments(self) -> None:
        version = Version.parse("1!2.3rc4.post5.dev6+local.7")
        self.assertEqual(version.epoch, 1)
        self.assertEqual(version.release, (2, 3))
        self.assertEqual(version.pre, ("rc", 4))
        self.assertEqual(version.post, 5)
        self.assertEqual(version.dev, 6)
        self.assertEqual(version.local, "local.7")

    def test_normalised_spelling(self) -> None:
        self.assertEqual(str(Version.parse("V1.0-Alpha.1")), "1.0a1")
        self.assertEqual(str(Version.parse("1.0-2")), "1.0.post2")

    def test_invalid_version(self) -> None:
        with self.assertRaises(InvalidVersion):
            Version.parse("not-a-version")

    def test_ordering(self) -> None:
        ordered = ["1.0.dev0", "1.0a1", "1.0b2", "1.0rc1", "1.0", "1.0+local", "1.0.post1", "1.1", "1!0.5"]
        parsed = [Version.parse(v) for v in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1.0")), hash(Version.parse("1")))


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        self.assertTrue(satisfies("==1.2", "1.2.0"))
        self.assertFalse(satisfies("==1.2", "1.2.1"))
        self.assertTrue(satisfies("!=1.2", "1.3"))
        self.assertFalse(satisfies("!=1.2", "1.2"))
        self.assertTrue(satisfies(">=1.2", "1.2"))
        self.assertTrue(satisfies("<=1.2", "1.2"))
        self.assertFalse(satisfies(">1.2", "1.2"))
        self.assertFalse(satisfies("<1.2", "1.2"))
        self.assertTrue(satisfies(">=1.0,<2", "1.9"))
        self.assertFalse(satisfies(">=1.0,<2", "2.0"))

    def test_wildcard_equality(self) -> None:
        self.assertTrue(satisfies("==1.4.*", "1.4.9"))
        self.assertFalse(satisfies("==1.4.*", "1.5"))
        self.assertTrue(satisfies("!=1.4.*", "1.5"))

    def test_compatible_release_two_segments(self) -> None:
        self.assertTrue(satisfies("~=2.2", "2.2"))
        self.assertTrue(satisfies("~=2.2", "2.9"))
        self.assertFalse(satisfies("~=2.2", "3.0"))
        self.assertFalse(satisfies("~=2.2", "2.1"))

    def test_compatible_release_three_segments(self) -> None:
        self.assertTrue(satisfies("~=1.4.5", "1.4.5"))
        self.assertTrue(satisfies("~=1.4.5", "1.4.99"))
        self.assertFalse(satisfies("~=1.4.5", "1.5.0"))
        self.assertFalse(satisfies("~=1.4.5", "1.4.4"))

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse("~=1")

    def test_exclusive_bounds_skip_pre_and_post_of_target(self) -> None:
        self.assertFalse(satisfies(">1.0", "1.0.post1"))
        self.assertTrue(satisfies(">1.0", "1.0.1"))
        self.assertFalse(SpecifierSet.parse("<2.0").contains("2.0rc1", prereleases=True))

    def test_prereleases_need_opt_in(self) -> None:
        self.assertFalse(satisfies(">=1.0", "2.0b1"))
        self.assertTrue(satisfies(">=2.0b1", "2.0b1"))
        self.assertTrue(SpecifierSet.parse(">=1.0").contains("2.0b1", prereleases=True))

    def test_invalid_specifiers(self) -> None:
        for text in ("=>1.0", ">=1.*", "==1.0rc1.*", "==banana"):
            with self.subTest(text=text), self.assertRaises(InvalidSpecifier):
                SpecifierSet.parse(text)


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitive_versions(self) -> None:
        index = {
            "app": {"1.0": {"lib": "~=2.1"}, "1.1": {"lib": "~=2.1", "Extra_Tool": ">=0.5"}},
            "lib": {"2.0": {}, "2.1": {}, "2.4": {}, "3.0": {}},
            "extra-tool": {"0.4": {}, "0.6": {}, "0.7b1": {}},
        }
        result = resolve({"app": ""}, index)
        self.assertEqual({name: str(v) for name, v in result.items()}, {"app": "1.1", "extra-tool": "0.6", "lib": "2.4"})
        self.assertEqual(list(result), ["app", "extra-tool", "lib"])

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "a": {"1.0": {"c": "<2"}, "2.0": {"c": ">=2"}},
            "b": {"1.0": {"c": "<2"}},
            "c": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual({name: str(v) for name, v in result.items()}, {"a": "1.0", "b": "1.0", "c": "1.5"})

    def test_backtracks_when_dependency_already_selected(self) -> None:
        index = {
            "a": {"1.0": {}, "2.0": {}},
            "b": {"1.0": {"a": "<2"}, "2.0": {"a": ">=3"}},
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
        self.assertEqual(
            ctx.exception.conflicts,
            (
                "no version of 'c' satisfies >=2 (required by a==1.0), <2 (required by b==1.0); "
                "available versions: 2.0, 1.0",
            ),
        )
        self.assertIn("unable to resolve dependencies", str(ctx.exception))

    def test_missing_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"ghost": ">=1"}, {})
        self.assertIn("package 'ghost' is not available", ctx.exception.conflicts[0])

    def test_already_selected_clash_is_reported(self) -> None:
        index = {"a": {"1.0": {}}, "b": {"1.0": {"a": ">=2"}}}
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"a": "", "b": ""}, index)
        self.assertIn("b==1.0 requires a>=2, but a==1.0 is already selected", ctx.exception.conflicts)


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        text = (
            "# generated\n"
            "--index-url https://example.invalid/simple\n"
            "\n"
            f"Requests[socks]==2.31.0 ; python_version >= '3.8' \\\n"
            f"    --hash={HASH_B} \\\n"
            f"    --hash={HASH_A}\n"
            "idna==3.6  # pinned\n"
        )
        pins = parse_lockfile(text)
        self.assertEqual(list(pins), ["idna", "requests"])
        self.assertEqual(pins["requests"], LockedPin("requests", "2.31.0", (HASH_A, HASH_B)))
        self.assertEqual(pins["idna"], LockedPin("idna", "3.6"))

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 2"):
            parse_lockfile("a==1.0\nb>=1.0\n")

    def test_rejects_duplicates(self) -> None:
        with self.assertRaisesRegex(LockfileError, "duplicate"):
            parse_lockfile("Foo_Bar==1.0\nfoo-bar==1.0\n")

    def test_rejects_invalid_version(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lockfile("a==banana\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = parse_lockfile(
            f"alpha==1.0 --hash={HASH_A}\n"
            "beta==2.0\n"
            "gamma==3.0\n"
            f"delta==1.0 --hash={HASH_A}\n"
            "epsilon==1.0\n"
        )
        self.current = parse_lockfile(
            f"alpha==1.0.0 --hash={HASH_B}\n"
            "beta==2.1\n"
            "gamma==2.9\n"
            f"delta==1.0 --hash={HASH_A}\n"
            "zeta==0.1\n"
        )
        self.report = detect_drift(self.baseline, self.current)

    def test_classifies_every_kind(self) -> None:
        kinds = {change.name: change.kind for change in self.report.changes}
        self.assertEqual(
            kinds,
            {
                "alpha": "hash-mismatch",
                "beta": "upgraded",
                "epsilon": "removed",
                "gamma": "downgraded",
                "zeta": "added",
            },
        )
        self.assertEqual([c.name for c in self.report.changes], sorted(kinds))

    def test_hash_mismatch_detection(self) -> None:
        unchanged = {"a": LockedPin("a", "1.0", (HASH_A,))}
        self.assertFalse(detect_drift(unchanged, unchanged).has_drift)
        for current_hashes in ((HASH_B,), (HASH_A, HASH_B), ()):
            with self.subTest(current_hashes=current_hashes):
                report = detect_drift(unchanged, {"a": LockedPin("a", "1.0", current_hashes)})
                self.assertEqual([c.kind for c in report.changes], ["hash-mismatch"])

    def test_version_change_wins_over_hash_change(self) -> None:
        report = detect_drift({"a": LockedPin("a", "1.0", (HASH_A,))}, {"a": LockedPin("a", "1.1", (HASH_B,))})
        self.assertEqual(report.changes[0].kind, "upgraded")

    def test_summary_counts(self) -> None:
        self.assertEqual(
            self.report.summary(),
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash-mismatch": 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        baseline = parse_lockfile(f"zlib==1.0\nAlpha==1.0 --hash={HASH_A}\nmid==2.0\n")
        current = parse_lockfile(f"alpha==1.0 --hash={HASH_B}\nmid==1.5\nnew==0.1\n")
        self.report = detect_drift(baseline, current)

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "| Package | Change | Baseline | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | hash-mismatch | 1.0 | 1.0 |\n"
            "| mid | downgraded | 2.0 | 1.5 |\n"
            "| new | added | - | 0.1 |\n"
            "| zlib | removed | 1.0 | - |\n"
            "\n"
            "Summary: 1 added, 1 removed, 0 upgraded, 1 downgraded, 1 hash-mismatch\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(render_markdown(DriftReport()), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_report(self) -> None:
        payload = json.loads(render_json(self.report))
        self.assertTrue(payload["has_drift"])
        self.assertEqual([c["name"] for c in payload["changes"]], ["alpha", "mid", "new", "zlib"])
        self.assertEqual(
            payload["changes"][0],
            {
                "name": "alpha",
                "kind": "hash-mismatch",
                "baseline_version": "1.0",
                "current_version": "1.0",
                "baseline_hashes": [HASH_A],
                "current_hashes": [HASH_B],
            },
        )
        self.assertEqual(payload["changes"][2]["baseline_version"], None)
        self.assertEqual(payload["summary"]["downgraded"], 1)

    def test_rendering_is_deterministic_regardless_of_input_order(self) -> None:
        shuffled = DriftReport(tuple(reversed(self.report.changes)))
        self.assertEqual(render_json(shuffled), render_json(self.report))
        self.assertEqual(render_markdown(shuffled), render_markdown(self.report))
        self.assertTrue(render_json(self.report).endswith("}\n"))


if __name__ == "__main__":
    unittest.main()
