import json
import unittest

from repo_ready.lockfile_reconciler_l23_b01 import (
    DOWNGRADED,
    HASH_MISMATCH,
    LockfileError,
    LockedPin,
    detect_drift,
    parse_lockfile,
    reconcile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionConflict,
    parse_specifiers,
    parse_version,
    resolve,
    satisfies,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64


class TestVersionParsing(unittest.TestCase):
    def test_normalises_alternative_spellings(self) -> None:
        self.assertEqual(str(parse_version("1.0-ALPHA.2")), "1.0a2")
        self.assertEqual(str(parse_version("v2.1-3")), "2.1.post3")
        self.assertEqual(str(parse_version("1!3.0rc1.dev4+Ubuntu.7")), "1!3.0rc1.dev4+ubuntu.7")
        self.assertEqual(str(parse_version("1.0.rev")), "1.0.post0")

    def test_rejects_invalid_versions(self) -> None:
        for text in ("", "abc", "1..0", "1.0+"):
            with self.assertRaises(InvalidVersion, msg=text):
                parse_version(text)

    def test_ordering_follows_pep440(self) -> None:
        ordered = [
            "1.0.dev1", "1.0a1", "1.0a2.dev1", "1.0a2", "1.0b1", "1.0rc1",
            "1.0", "1.0+local", "1.0.post1.dev1", "1.0.post1", "1.1", "1!0.1",
        ]
        versions = [parse_version(text) for text in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(parse_version("1.0"), parse_version("1.0.0"))
        self.assertEqual(hash(parse_version("1.0")), hash(parse_version("1")))


class TestConstraints(unittest.TestCase):
    def test_basic_operators(self) -> None:
        self.assertTrue(satisfies("1.5", "==1.5.0"))
        self.assertFalse(satisfies("1.5", "!=1.5"))
        self.assertTrue(satisfies("2.0", ">=2.0"))
        self.assertTrue(satisfies("2.0", "<=2.0"))
        self.assertFalse(satisfies("2.0", ">2.0"))
        self.assertFalse(satisfies("2.0", "<2.0"))
        self.assertTrue(satisfies("1.9", ">=1.0,<2.0,!=1.5"))

    def test_compatible_release(self) -> None:
        self.assertTrue(satisfies("2.2", "~=2.2"))
        self.assertTrue(satisfies("2.9.1", "~=2.2"))
        self.assertFalse(satisfies("3.0", "~=2.2"))
        self.assertFalse(satisfies("2.1", "~=2.2"))
        self.assertTrue(satisfies("1.4.9", "~=1.4.5"))
        self.assertFalse(satisfies("1.5.0", "~=1.4.5"))
        self.assertFalse(satisfies("1.4.4", "~=1.4.5"))
        self.assertTrue(satisfies("1.4.5.post1", "~=1.4.5"))

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(InvalidSpecifier):
            parse_specifiers("~=1")

    def test_wildcards(self) -> None:
        self.assertTrue(satisfies("1.4.7", "==1.4.*"))
        self.assertFalse(satisfies("1.5.0", "==1.4.*"))
        self.assertFalse(satisfies("1.4.7", "!=1.4.*"))
        with self.assertRaises(InvalidSpecifier):
            parse_specifiers(">=1.4.*")

    def test_exclusive_bounds_skip_pre_and_post_of_bound(self) -> None:
        self.assertFalse(satisfies("2.0rc1", "<2.0"))
        self.assertTrue(satisfies("2.0rc1", "<2.0rc2"))
        self.assertFalse(satisfies("2.0.post1", ">2.0"))
        self.assertTrue(satisfies("2.0.post2", ">2.0.post1"))

    def test_local_versions_ignored_unless_specified(self) -> None:
        self.assertTrue(satisfies("1.0+abc", "==1.0"))
        self.assertFalse(satisfies("1.0+abc", "==1.0+xyz"))

    def test_empty_and_invalid_specifiers(self) -> None:
        self.assertTrue(satisfies("0.0.1", ""))
        self.assertTrue(satisfies("0.0.1", "*"))
        with self.assertRaises(InvalidSpecifier):
            parse_specifiers("=>1.0")
        with self.assertRaises(InvalidSpecifier):
            parse_specifiers(">=bogus")


class TestResolver(unittest.TestCase):
    def test_selects_highest_compatible_transitive_versions(self) -> None:
        index = {
            "app": {"1.0": {"lib": "~=1.2"}},
            "lib": {"1.1": {}, "1.2": {"util": ">=2"}, "1.9": {"util": ">=2,<3"}, "2.0": {}},
            "util": {"1.0": {}, "2.5": {}, "3.0": {}},
        }
        result = resolve({"app": ""}, index)
        self.assertEqual({name: str(v) for name, v in result.items()}, {"app": "1.0", "lib": "1.9", "util": "2.5"})
        self.assertEqual(list(result), ["app", "lib", "util"])

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "a": {"1.0": {"c": "<2"}, "2.0": {"c": ">=2"}},
            "b": {"1.0": {"c": "~=1.1"}},
            "c": {"1.0": {}, "1.1": {}, "1.5": {}, "2.0": {}},
        }
        result = resolve({"a": ">=1", "b": ""}, index)
        self.assertEqual({name: str(v) for name, v in result.items()}, {"a": "1.0", "b": "1.0", "c": "1.5"})

    def test_backtracks_when_dependency_clashes_with_existing_pin(self) -> None:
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
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve({"a": "", "b": ""}, index)
        message = str(ctx.exception)
        self.assertIn("no version of c satisfies >=2 (from a 1.0), <2 (from b 1.0)", message)
        self.assertIn("available: 1.0, 2.0", message)

    def test_missing_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve({"app": ""}, {"app": {"1.0": {"Ghost_Pkg": ">=1"}}})
        self.assertIn("ghost-pkg is not available (required by >=1 (from app 1.0))", str(ctx.exception))

    def test_names_are_normalised(self) -> None:
        index = {"Zope.Interface": {"5.0": {}}}
        result = resolve({"zope_interface": ">=5"}, index)
        self.assertEqual(list(result), ["zope-interface"])


BASELINE = f"""\
# generated lockfile
--index-url https://pypi.org/simple
requests==2.31.0 \\
    --hash={HASH_A}
idna==3.6 ; python_version >= "3.8"
urllib3==2.0.7
six==1.16.0
Certifi==2023.7.22 --hash={HASH_A}
"""

CURRENT = f"""\
requests==2.31.0 \\
    --hash={HASH_B}
idna==3.4
urllib3==2.1.0
certifi==2023.7.22 --hash={HASH_A}
charset_normalizer[extra]==3.3.2
"""


class TestLockfileParsing(unittest.TestCase):
    def test_parses_pins_hashes_markers_and_continuations(self) -> None:
        pins = parse_lockfile(BASELINE)
        self.assertEqual(list(pins), ["certifi", "idna", "requests", "six", "urllib3"])
        self.assertEqual(pins["requests"], LockedPin("requests", "2.31.0", (HASH_A,)))
        self.assertEqual(pins["idna"].version, "3.6")
        self.assertEqual(pins["certifi"].hashes, (HASH_A,))

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 2"):
            parse_lockfile("six==1.16.0\nrequests>=2\n")

    def test_rejects_duplicates_and_bad_versions(self) -> None:
        with self.assertRaisesRegex(LockfileError, "duplicate"):
            parse_lockfile("six==1.0\nSix==1.1\n")
        with self.assertRaisesRegex(LockfileError, "invalid version"):
            parse_lockfile("six==not-a-version\n")


class TestDriftDetection(unittest.TestCase):
    def test_classifies_every_change_kind(self) -> None:
        report = reconcile(BASELINE, CURRENT)
        kinds = {change.name: change.kind for change in report.changes}
        self.assertEqual(
            kinds,
            {
                "charset-normalizer": "added",
                "idna": "downgraded",
                "requests": "hash-mismatch",
                "six": "removed",
                "urllib3": "upgraded",
            },
        )
        self.assertEqual([c.name for c in report.changes], sorted(kinds))

    def test_hash_mismatch_detection(self) -> None:
        old = {"pkg": LockedPin("pkg", "1.0", (HASH_A,))}
        same = {"pkg": LockedPin("pkg", "1.0.0", (HASH_A,))}
        changed = {"pkg": LockedPin("pkg", "1.0", (HASH_B,))}
        dropped = {"pkg": LockedPin("pkg", "1.0")}
        self.assertFalse(detect_drift(old, same).has_drift)
        self.assertEqual(detect_drift(old, changed).changes[0].kind, HASH_MISMATCH)
        self.assertEqual(detect_drift(old, dropped).changes[0].kind, HASH_MISMATCH)

    def test_version_change_takes_precedence_over_hashes(self) -> None:
        old = {"pkg": LockedPin("pkg", "2.0", (HASH_A,))}
        new = {"pkg": LockedPin("pkg", "1.9", (HASH_B,))}
        self.assertEqual(detect_drift(old, new).changes[0].kind, DOWNGRADED)


class TestReportRendering(unittest.TestCase):
    def test_markdown_report(self) -> None:
        expected = (
            "# Lockfile drift report\n"
            "\n"
            "Summary: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch\n"
            "\n"
            "| Package | Change | Baseline | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| charset-normalizer | added | - | 3.3.2 |\n"
            "| idna | downgraded | 3.6 | 3.4 |\n"
            "| requests | hash-mismatch | 2.31.0 | 2.31.0 |\n"
            "| six | removed | 1.16.0 | - |\n"
            "| urllib3 | upgraded | 2.0.7 | 2.1.0 |\n"
        )
        self.assertEqual(render_markdown(reconcile(BASELINE, CURRENT)), expected)

    def test_markdown_without_drift(self) -> None:
        report = reconcile(BASELINE, BASELINE)
        self.assertEqual(render_markdown(report), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_report_is_sorted_and_deterministic(self) -> None:
        report = reconcile(BASELINE, CURRENT)
        rendered = render_json(report)
        self.assertEqual(rendered, render_json(reconcile(BASELINE, CURRENT)))
        payload = json.loads(rendered)
        self.assertTrue(payload["has_drift"])
        self.assertEqual(
            [change["name"] for change in payload["changes"]],
            ["charset-normalizer", "idna", "requests", "six", "urllib3"],
        )
        self.assertEqual(payload["summary"]["hash-mismatch"], 1)
        requests = payload["changes"][2]
        self.assertEqual(
            requests,
            {
                "baseline_hashes": [HASH_A],
                "baseline_version": "2.31.0",
                "change": "hash-mismatch",
                "current_hashes": [HASH_B],
                "current_version": "2.31.0",
                "name": "requests",
            },
        )
        self.assertEqual(list(json.loads(rendered)), sorted(payload))


if __name__ == "__main__":
    unittest.main()
