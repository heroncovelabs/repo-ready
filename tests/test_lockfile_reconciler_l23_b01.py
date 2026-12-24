import json
import unittest

from repo_ready.lockfile_reconciler_l23_b01 import (
    ADDED,
    DOWNGRADED,
    HASH_MISMATCH,
    REMOVED,
    UPGRADED,
    LockedPin,
    LockfileError,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionConflict,
    SpecifierSet,
    Version,
    resolve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64
HASH_C = "sha256:" + "c" * 64


def matches(spec: str, version: str, prereleases: bool = False) -> bool:
    return SpecifierSet.parse(spec).contains(version, prereleases)


class TestVersion(unittest.TestCase):
    def test_parse_normalises_segments(self) -> None:
        version = Version.parse("1!2.0.0-RC1.post2.dev3+Ubuntu.1")
        self.assertEqual(version.epoch, 1)
        self.assertEqual(version.release, (2, 0, 0))
        self.assertEqual(version.pre, ("rc", 1))
        self.assertEqual((version.post, version.dev), (2, 3))
        self.assertEqual(str(version), "1!2.0.0rc1.post2.dev3+ubuntu.1")

    def test_invalid_version_raises(self) -> None:
        for text in ("", "1.0-foo", "abc", "1..2"):
            with self.subTest(text=text), self.assertRaises(InvalidVersion):
                Version.parse(text)

    def test_ordering_follows_pep440(self) -> None:
        ordered = [
            "1.0.dev0", "1.0a1.dev1", "1.0a1", "1.0b2", "1.0rc1", "1.0",
            "1.0+local", "1.0.post1.dev0", "1.0.post1", "1.1", "1!0.1",
        ]
        parsed = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1.0")), hash(Version.parse("1")))


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        cases = [
            ("==1.4", "1.4.0", True),
            ("==1.4", "1.4.1", False),
            ("!=1.4", "1.4.1", True),
            ("!=1.4", "1.4", False),
            (">=1.4", "1.4", True),
            (">=1.4", "1.3.9", False),
            ("<=1.4", "1.4", True),
            ("<=1.4", "1.4.1", False),
            (">1.4", "1.4.1", True),
            (">1.4", "1.4", False),
            ("<1.4", "1.3", True),
            ("<1.4", "1.4", False),
            (">=1.0,<2.0", "1.9.9", True),
            (">=1.0,<2.0", "2.0", False),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertEqual(matches(spec, version), expected)

    def test_compatible_release(self) -> None:
        cases = [
            ("~=2.2", "2.2", True),
            ("~=2.2", "2.9", True),
            ("~=2.2", "3.0", False),
            ("~=2.2", "2.1", False),
            ("~=1.4.5", "1.4.5", True),
            ("~=1.4.5", "1.4.99", True),
            ("~=1.4.5", "1.5.0", False),
            ("~=1.4.5", "1.4.4", False),
            ("~=2.2.post3", "2.2.post3", True),
            ("~=2.2.post3", "2.3", True),
            ("~=2.2.post3", "2.2", False),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertEqual(matches(spec, version), expected)

    def test_compatible_release_needs_two_segments(self) -> None:
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse("~=1")

    def test_wildcards(self) -> None:
        self.assertTrue(matches("==1.4.*", "1.4.7"))
        self.assertTrue(matches("==1.4.*", "1.4"))
        self.assertFalse(matches("==1.4.*", "1.5"))
        self.assertFalse(matches("!=1.4.*", "1.4.2"))
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse(">=1.4.*")

    def test_exclusive_bounds_skip_pre_and_post_releases(self) -> None:
        self.assertFalse(matches(">1.7", "1.7.post1"))
        self.assertTrue(matches(">1.7.post1", "1.7.post2"))
        self.assertFalse(matches("<2.0", "2.0rc1", prereleases=True))
        self.assertTrue(matches("<2.0rc2", "2.0rc1"))

    def test_prereleases_excluded_unless_requested(self) -> None:
        self.assertFalse(matches(">=1.0", "2.0b1"))
        self.assertTrue(matches(">=1.0", "2.0b1", prereleases=True))
        self.assertTrue(matches(">=2.0b1", "2.0b1"))

    def test_local_versions(self) -> None:
        self.assertTrue(matches("==1.0", "1.0+cpu"))
        self.assertFalse(matches("==1.0+gpu", "1.0+cpu"))
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse(">=1.0+cpu")

    def test_invalid_operator(self) -> None:
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse("=>1.0")


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitive_versions(self) -> None:
        index = {
            "app": {"1.0": {"Web_Lib": "~=2.1"}, "2.0": {"web-lib": ">=3"}},
            "web-lib": {"2.1": {"util": ">=1"}, "2.4": {"util": "<2"}, "3.0": {}},
            "util": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        pins = resolve(["app<2"], index)
        self.assertEqual(
            {name: str(version) for name, version in pins.items()},
            {"app": "1.0", "util": "1.5", "web-lib": "2.4"},
        )
        self.assertEqual(list(pins), ["app", "util", "web-lib"])

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "left": {"1.0": {"shared": "<2"}, "2.0": {"shared": ">=2"}},
            "right": {"1.0": {"shared": "~=1.1"}},
            "shared": {"1.0": {}, "1.1": {}, "1.3": {}, "2.0": {}},
        }
        pins = resolve(["left", "right"], index)
        self.assertEqual(
            {name: str(version) for name, version in pins.items()},
            {"left": "1.0", "right": "1.0", "shared": "1.3"},
        )

    def test_backtracks_when_dependency_conflicts_with_existing_pin(self) -> None:
        index = {
            "alpha": {"1.0": {}, "2.0": {}},
            "beta": {"1.0": {"alpha": "<2"}},
        }
        pins = resolve(["alpha", "beta"], index)
        self.assertEqual(str(pins["alpha"]), "1.0")

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "left": {"1.0": {"shared": ">=2"}},
            "right": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve(["left", "right"], index)
        message = str(ctx.exception)
        self.assertIn("no version of shared satisfies", message)
        self.assertIn(">=2 (required by left==1.0)", message)
        self.assertIn("<2 (required by right==1.0)", message)
        self.assertIn("available: 1.0, 2.0", message)

    def test_missing_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve(["app"], {"app": {"1.0": {"ghost": ">=1"}}})
        self.assertEqual(
            ctx.exception.conflicts,
            ("ghost is not available in the index (required by app==1.0)",),
        )

    def test_prereleases_only_when_enabled(self) -> None:
        index = {"lib": {"1.0": {}, "2.0rc1": {}}}
        self.assertEqual(str(resolve(["lib"], index)["lib"]), "1.0")
        self.assertEqual(str(resolve(["lib"], index, prereleases=True)["lib"]), "2.0rc1")


LOCK_BASE = f"""\
# generated lockfile
--index-url https://pypi.org/simple
requests==2.31.0 \\
    --hash={HASH_A} \\
    --hash={HASH_B}
Six==1.16.0
urllib3==2.0.7 ; python_version >= "3.8"
idna==3.4
certifi==2023.7.22 --hash={HASH_A}
"""

LOCK_NEW = f"""\
requests==2.31.0 --hash={HASH_C} --hash={HASH_A}
urllib3==1.26.18
idna==3.6
certifi==2023.7.22 --hash={HASH_A}
charset-normalizer[unicode]==3.3.2
"""


class TestLockfileParsing(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        pins = parse_lockfile(LOCK_BASE)
        self.assertEqual(sorted(pins), ["certifi", "idna", "requests", "six", "urllib3"])
        self.assertEqual(pins["requests"], LockedPin("requests", "2.31.0", (HASH_A, HASH_B)))
        self.assertEqual(pins["urllib3"].version, "2.0.7")
        self.assertEqual(pins["six"].hashes, ())

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 2"):
            parse_lockfile("idna==3.4\nrequests>=2\n")

    def test_rejects_duplicates_and_bad_versions(self) -> None:
        with self.assertRaisesRegex(LockfileError, "duplicate pin for six"):
            parse_lockfile("six==1.0\nSIX==1.1\n")
        with self.assertRaises(LockfileError):
            parse_lockfile("six==not-a-version\n")


class TestDriftDetection(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(LOCK_BASE), parse_lockfile(LOCK_NEW))

    def test_classifies_every_kind(self) -> None:
        kinds = {entry.name: entry.kind for entry in self.report.entries}
        self.assertEqual(
            kinds,
            {
                "charset-normalizer": ADDED,
                "idna": UPGRADED,
                "requests": HASH_MISMATCH,
                "six": REMOVED,
                "urllib3": DOWNGRADED,
            },
        )
        self.assertEqual([entry.name for entry in self.report.entries], sorted(kinds))

    def test_hash_mismatch_records_both_hash_sets(self) -> None:
        entry = next(e for e in self.report.entries if e.kind == HASH_MISMATCH)
        self.assertEqual(entry.old_hashes, (HASH_A, HASH_B))
        self.assertEqual(entry.new_hashes, (HASH_A, HASH_C))

    def test_hash_order_and_missing_hashes_are_not_drift(self) -> None:
        base = parse_lockfile(f"a==1.0 --hash={HASH_A} --hash={HASH_B}\nb==1.0 --hash={HASH_A}\n")
        new = parse_lockfile(f"a==1.0.0 --hash={HASH_B} --hash={HASH_A}\nb==1.0\n")
        self.assertFalse(detect_drift(base, new).has_drift)

    def test_version_comparison_uses_pep440_order(self) -> None:
        report = detect_drift(parse_lockfile("lib==1.0rc1\n"), parse_lockfile("lib==1.0\n"))
        self.assertEqual(report.entries[0].kind, UPGRADED)


class TestReportRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(LOCK_BASE), parse_lockfile(LOCK_NEW))

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "added: 1, removed: 1, upgraded: 1, downgraded: 1, hash-mismatch: 1\n"
            "\n"
            "| Package | Change | Baseline | Candidate |\n"
            "| --- | --- | --- | --- |\n"
            "| charset-normalizer | added | - | 3.3.2 |\n"
            "| idna | upgraded | 3.4 | 3.6 |\n"
            "| requests | hash-mismatch | 2.31.0 | 2.31.0 |\n"
            "| six | removed | 1.16.0 | - |\n"
            "| urllib3 | downgraded | 2.0.7 | 1.26.18 |\n",
        )

    def test_markdown_without_drift(self) -> None:
        report = detect_drift(parse_lockfile(LOCK_BASE), parse_lockfile(LOCK_BASE))
        self.assertEqual(render_markdown(report), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_report(self) -> None:
        rendered = render_json(self.report)
        payload = json.loads(rendered)
        self.assertTrue(payload["has_drift"])
        self.assertEqual(
            payload["summary"],
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash-mismatch": 1},
        )
        self.assertEqual(
            [entry["name"] for entry in payload["entries"]],
            ["charset-normalizer", "idna", "requests", "six", "urllib3"],
        )
        self.assertEqual(
            payload["entries"][4],
            {
                "name": "urllib3",
                "kind": "downgraded",
                "old_version": "2.0.7",
                "new_version": "1.26.18",
                "old_hashes": [],
                "new_hashes": [],
            },
        )

    def test_rendering_is_deterministic_regardless_of_input_order(self) -> None:
        reversed_new = "\n".join(reversed(LOCK_NEW.splitlines())) + "\n"
        other = detect_drift(parse_lockfile(LOCK_BASE), parse_lockfile(reversed_new))
        self.assertEqual(render_json(other), render_json(self.report))
        self.assertEqual(render_markdown(other), render_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
