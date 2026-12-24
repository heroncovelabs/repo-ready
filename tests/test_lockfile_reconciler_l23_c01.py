import json
import unittest

from repo_ready.lockfile_reconciler_l23_c01 import (
    DriftReport,
    LockedPin,
    LockfileParseError,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_c01 import (
    InvalidRequirement,
    InvalidVersion,
    ResolutionError,
    SpecifierSet,
    Version,
    resolve,
)

V = Version.parse


def matches(specifier: str, version: str) -> bool:
    return SpecifierSet.parse(specifier).contains(V(version))


def pins(result: dict[str, Version]) -> dict[str, str]:
    return {name: str(version) for name, version in result.items()}


class TestVersion(unittest.TestCase):
    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev1",
            "1.0a1",
            "1.0a2.dev1",
            "1.0a2",
            "1.0b1",
            "1.0rc1",
            "1.0",
            "1.0+local.1",
            "1.0.post1.dev1",
            "1.0.post1",
            "1.1",
            "1!0.1",
        ]
        parsed = [V(text) for text in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(V("1.0"), V("1.0.0"))
        self.assertEqual(hash(V("1.0")), hash(V("1.0.0")))

    def test_normalisation(self) -> None:
        self.assertEqual(str(V("v1.0-ALPHA.2")), "1.0a2")
        self.assertEqual(str(V("2!1.0-r3.dev0+Ubuntu-1")), "2!1.0.post3.dev0+ubuntu.1")
        self.assertEqual(str(V("1.0-4")), "1.0.post4")

    def test_invalid_version(self) -> None:
        with self.assertRaises(InvalidVersion):
            V("not-a-version")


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
        self.assertTrue(matches(">=1.0,<2", "1.9.9"))
        self.assertFalse(matches(">=1.0,<2", "2.0"))

    def test_compatible_release_two_segments(self) -> None:
        self.assertTrue(matches("~=2.2", "2.2"))
        self.assertTrue(matches("~=2.2", "2.9.1"))
        self.assertFalse(matches("~=2.2", "3.0"))
        self.assertFalse(matches("~=2.2", "2.1"))

    def test_compatible_release_three_segments(self) -> None:
        self.assertTrue(matches("~=1.4.5", "1.4.5"))
        self.assertTrue(matches("~=1.4.5", "1.4.9.post1"))
        self.assertFalse(matches("~=1.4.5", "1.5.0"))
        self.assertFalse(matches("~=1.4.5", "1.4.4"))

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(InvalidRequirement):
            SpecifierSet.parse("~=1")

    def test_wildcards(self) -> None:
        self.assertTrue(matches("==1.4.*", "1.4.7"))
        self.assertFalse(matches("==1.4.*", "1.5"))
        self.assertTrue(matches("!=1.4.*", "1.5"))
        with self.assertRaises(InvalidRequirement):
            SpecifierSet.parse(">=1.4.*")

    def test_local_versions_match_public_pin(self) -> None:
        self.assertTrue(matches("==1.0", "1.0+cpu"))
        self.assertFalse(matches("==1.0+gpu", "1.0+cpu"))

    def test_prereleases_need_explicit_opt_in(self) -> None:
        self.assertFalse(matches(">=1.0", "2.0b1"))
        self.assertTrue(matches(">=2.0b1", "2.0b2"))
        self.assertTrue(SpecifierSet.parse(">=1.0").contains(V("2.0b1"), prereleases=True))

    def test_invalid_specifier(self) -> None:
        with self.assertRaises(InvalidRequirement):
            SpecifierSet.parse("=>1.0")


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitively(self) -> None:
        index = {
            "app": {"1.0": ["lib~=1.2"], "2.0": ["lib>=3"]},
            "lib": {"1.1": [], "1.2": ["util"], "1.9": ["util<2"], "3.0": []},
            "util": {"1.0": [], "1.5": [], "2.0": []},
        }
        self.assertEqual(
            pins(resolve(["app<2"], index)),
            {"app": "1.0", "lib": "1.9", "util": "1.5"},
        )

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "a": {"1.0": ["c<2"], "2.0": ["c>=2"]},
            "b": {"1.0": ["c<2"]},
            "c": {"1.0": [], "2.0": []},
        }
        self.assertEqual(
            pins(resolve(["a", "b"], index)),
            {"a": "1.0", "b": "1.0", "c": "1.0"},
        )

    def test_backtracks_when_pinned_package_violates_later_requirement(self) -> None:
        index = {
            "a": {"1.0": [], "2.0": []},
            "b": {"1.0": ["a<2"], "2.0": ["a<2", "missing"]},
        }
        self.assertEqual(pins(resolve(["a", "b"], index)), {"a": "1.0", "b": "1.0"})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": ["c>=2"]},
            "b": {"1.0": ["c<2"]},
            "c": {"1.0": [], "2.0": []},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["a", "b"], index)
        message = str(ctx.exception)
        self.assertEqual(ctx.exception.conflict.package, "c")
        self.assertIn("c>=2 (required by a==1.0)", message)
        self.assertIn("c<2 (required by b==1.0)", message)
        self.assertIn("available versions: 1.0, 2.0", message)

    def test_missing_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["ghost>=1"], {})
        self.assertIn("no versions of 'ghost' are available (required by <root>)", str(ctx.exception))

    def test_names_are_normalised_and_result_sorted(self) -> None:
        index = {"Zope.Interface": {"5.0": []}, "attrs": {"23.1": []}}
        result = resolve(["zope_interface", "attrs"], index)
        self.assertEqual(list(result), ["attrs", "zope-interface"])


LOCK_BASE = """\
# generated
--index-url https://example.invalid/simple
alpha==1.0.0 \\
    --hash=sha256:aaaa \\
    --hash=sha256:bbbb
beta==2.0  # pinned
gamma[extra]==3.1 ; python_version >= "3.8" --hash=sha256:cccc
delta==0.9
removed-pkg==1.0
"""

LOCK_NEW = """\
alpha==1.0 --hash=sha256:aaaa --hash=sha256:dddd
Beta==2.1
gamma==3.0 --hash=sha256:cccc
delta==0.9 --hash=sha256:eeee
new_pkg==0.1
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        parsed = parse_lockfile(LOCK_BASE)
        self.assertEqual(list(parsed), ["alpha", "beta", "delta", "gamma", "removed-pkg"])
        self.assertEqual(parsed["alpha"].hashes, frozenset({"sha256:aaaa", "sha256:bbbb"}))
        self.assertEqual(parsed["gamma"], LockedPin("gamma", V("3.1"), frozenset({"sha256:cccc"})))
        self.assertEqual(parsed["beta"].hashes, frozenset())

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileParseError, "line 2"):
            parse_lockfile("alpha==1.0\nbeta>=2\n")

    def test_rejects_duplicates_and_bad_versions(self) -> None:
        with self.assertRaisesRegex(LockfileParseError, "duplicate"):
            parse_lockfile("alpha==1.0\nAlpha==1.1\n")
        with self.assertRaisesRegex(LockfileParseError, "invalid PEP 440"):
            parse_lockfile("alpha==banana\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(LOCK_BASE), parse_lockfile(LOCK_NEW))

    def test_classifies_every_kind(self) -> None:
        kinds = {change.name: change.kind for change in self.report.changes}
        self.assertEqual(
            kinds,
            {
                "alpha": "hash-mismatch",
                "beta": "upgraded",
                "gamma": "downgraded",
                "new-pkg": "added",
                "removed-pkg": "removed",
            },
        )

    def test_changes_sorted_by_name(self) -> None:
        names = [change.name for change in self.report.changes]
        self.assertEqual(names, sorted(names))

    def test_hash_added_to_unhashed_pin_is_not_mismatch(self) -> None:
        self.assertNotIn("delta", {change.name for change in self.report.changes})

    def test_identical_lockfiles_have_no_drift(self) -> None:
        base = parse_lockfile(LOCK_BASE)
        self.assertFalse(detect_drift(base, base).has_drift)

    def test_counts(self) -> None:
        self.assertEqual(
            self.report.counts(),
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash-mismatch": 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(LOCK_BASE), parse_lockfile(LOCK_NEW))

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "Summary: added: 1, removed: 1, upgraded: 1, downgraded: 1, hash-mismatch: 1\n"
            "\n"
            "| Package | Change | Old | New |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | hash-mismatch | `1.0.0` | `1.0` |\n"
            "| beta | upgraded | `2.0` | `2.1` |\n"
            "| gamma | downgraded | `3.1` | `3.0` |\n"
            "| new-pkg | added | - | `0.1` |\n"
            "| removed-pkg | removed | `1.0` | - |\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(render_markdown(DriftReport()), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_report(self) -> None:
        rendered = render_json(self.report)
        payload = json.loads(rendered)
        self.assertTrue(payload["has_drift"])
        self.assertEqual(payload["summary"]["hash-mismatch"], 1)
        self.assertEqual(
            [change["name"] for change in payload["changes"]],
            ["alpha", "beta", "gamma", "new-pkg", "removed-pkg"],
        )
        self.assertEqual(
            payload["changes"][0],
            {
                "name": "alpha",
                "kind": "hash-mismatch",
                "old_version": "1.0.0",
                "new_version": "1.0",
                "old_hashes": ["sha256:aaaa", "sha256:bbbb"],
                "new_hashes": ["sha256:aaaa", "sha256:dddd"],
            },
        )
        self.assertEqual(payload["changes"][3]["old_version"], None)

    def test_json_is_deterministic(self) -> None:
        reordered = detect_drift(
            dict(reversed(parse_lockfile(LOCK_BASE).items())),
            dict(reversed(parse_lockfile(LOCK_NEW).items())),
        )
        self.assertEqual(render_json(reordered), render_json(self.report))
        self.assertTrue(render_json(self.report).endswith("}\n"))


if __name__ == "__main__":
    unittest.main()
