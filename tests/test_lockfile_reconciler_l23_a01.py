"""Tests for the PEP 440 solver and the lockfile drift reconciler."""

import json
import unittest

from repo_ready.lockfile_reconciler_l23_a01 import (
    LockfileParseError,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_a01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionConflict,
    SpecifierSet,
    Version,
    parse_requirement,
    parse_version,
    resolve,
)

H1 = "sha256:" + "a" * 64
H2 = "sha256:" + "b" * 64


class TestVersion(unittest.TestCase):
    def test_parse_and_normalize(self):
        self.assertEqual(str(parse_version("1.0.0-ALPHA.1")), "1.0.0a1")
        self.assertEqual(str(parse_version("v2!1.2-post3.dev4+Ubuntu.1")), "2!1.2.post3.dev4+ubuntu.1")
        self.assertEqual(str(parse_version("1.0-1")), "1.0.post1")
        self.assertEqual(parse_version("1.0"), parse_version("1.0.0"))

    def test_invalid(self):
        for bad in ["", "abc", "1..0", "1.0+", "1.0-beta-gamma"]:
            with self.assertRaises(InvalidVersion, msg=bad):
                parse_version(bad)

    def test_ordering(self):
        ordered = [
            "1.0.dev0", "1.0a1.dev1", "1.0a1", "1.0b2", "1.0rc1", "1.0",
            "1.0+local", "1.0.post1.dev0", "1.0.post1", "1.1", "1.10", "1!0.1",
        ]
        parsed = [parse_version(v) for v in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)
        self.assertLess(Version.parse("1.9"), Version.parse("1.10"))


class TestSpecifiers(unittest.TestCase):
    def check(self, spec, yes, no):
        s = SpecifierSet.parse(spec)
        for v in yes:
            self.assertTrue(s.contains(v, True), f"{v} should match {spec}")
        for v in no:
            self.assertFalse(s.contains(v, True), f"{v} should not match {spec}")

    def test_basic_operators(self):
        self.check("==1.2", ["1.2", "1.2.0", "1.2+local"], ["1.2.1", "1.3"])
        self.check("!=1.2", ["1.2.1", "1.1"], ["1.2.0"])
        self.check(">=1.2", ["1.2", "2.0"], ["1.1.9"])
        self.check("<=1.2", ["1.2", "1.0"], ["1.2.1"])
        self.check(">1.2", ["1.2.1", "1.3"], ["1.2", "1.2.post1"])
        self.check("<1.2", ["1.1"], ["1.2", "1.2rc1"])
        self.check("==1.2.*", ["1.2", "1.2.9"], ["1.3", "1.20"])
        self.check("!=1.2.*", ["1.3"], ["1.2.5"])
        self.check(">=1.0,<2", ["1.0", "1.9.9"], ["2.0", "0.9"])

    def test_compatible_release(self):
        self.check("~=2.2", ["2.2", "2.3", "2.9.1"], ["3.0", "2.1", "2.2rc1"])
        self.check("~=1.4.5", ["1.4.5", "1.4.99"], ["1.5.0", "1.4.4"])
        self.check("~=1.4.5a4", ["1.4.5a4", "1.4.5", "1.4.6"], ["1.4.5a3", "1.5"])
        self.check("~=1!2.0", ["1!2.5"], ["2.5"])
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse("~=1")

    def test_prerelease_policy(self):
        s = SpecifierSet.parse(">=1.0")
        self.assertFalse(s.contains("2.0b1"))
        self.assertTrue(SpecifierSet.parse(">=2.0b1").contains("2.0b2"))
        self.assertEqual([str(v) for v in s.filter(["1.0", "2.0b1", "1.5"])], ["1.5", "1.0"])
        self.assertEqual([str(v) for v in s.filter(["2.0b1"])], ["2.0b1"])

    def test_invalid_specifiers(self):
        for bad in ["=>1", ">=1.*", "~=1.0.*", ">=1,", ">1+local"]:
            with self.assertRaises(InvalidSpecifier, msg=bad):
                SpecifierSet.parse(bad)

    def test_parse_requirement(self):
        req = parse_requirement("My_Package[extra] >=1.0, <2 ; python_version>'3'")
        self.assertEqual(req.name, "my-package")
        self.assertTrue(req.specifier.contains("1.5"))
        self.assertFalse(req.specifier.contains("2.0"))


class TestResolve(unittest.TestCase):
    def test_highest_compatible_transitive(self):
        index = {
            "app": {"1.0": ["lib>=1.0", "util~=2.1"]},
            "lib": {"1.0": [], "1.5": ["util>=2.0"], "2.0": []},
            "util": {"2.0": [], "2.1": [], "2.4": [], "3.0": []},
        }
        self.assertEqual(resolve(["app"], index), {"app": "1.0", "lib": "2.0", "util": "2.4"})
        self.assertEqual(
            resolve(["app", "lib<2"], index), {"app": "1.0", "lib": "1.5", "util": "2.4"}
        )

    def test_diamond_conflict_backtracking(self):
        # top -> left, right; newest left needs shared>=2, right needs shared<2.
        index = {
            "top": {"1.0": ["left", "right"]},
            "left": {"2.0": ["shared>=2"], "1.0": ["shared>=1,<2"]},
            "right": {"1.0": ["shared<2"]},
            "shared": {"1.0": [], "1.5": [], "2.0": []},
        }
        result = resolve(["top"], index)
        self.assertEqual(result, {"left": "1.0", "right": "1.0", "shared": "1.5", "top": "1.0"})
        self.assertEqual(list(result), sorted(result))

    def test_backtrack_over_earlier_choice(self):
        index = {
            "a": {"2.0": ["b==1.0"], "1.0": ["b==2.0"]},
            "b": {"1.0": ["c>=5"], "2.0": []},
            "c": {"1.0": []},
        }
        self.assertEqual(resolve(["a"], index), {"a": "1.0", "b": "2.0"})

    def test_unsatisfiable_explanation(self):
        index = {
            "top": {"1.0": ["left", "right"]},
            "left": {"1.0": ["shared>=2"]},
            "right": {"1.0": ["shared<2"]},
            "shared": {"1.0": [], "2.0": []},
        }
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve(["top"], index)
        err = ctx.exception
        self.assertEqual(err.package, "shared")
        msg = str(err)
        self.assertIn("left==1.0 requires shared>=2", msg)
        self.assertIn("right==1.0 requires shared<2", msg)
        self.assertIn("available versions: 1.0, 2.0", msg)

    def test_missing_package(self):
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve(["ghost>=1"], {})
        self.assertIn("<root> requires ghost>=1", str(ctx.exception))
        self.assertIn("(none)", str(ctx.exception))

    def test_deterministic(self):
        index = {"x": {"1.0": ["y"], "1.1": ["y<2"]}, "y": {"1.0": [], "2.0": []}}
        results = {json.dumps(resolve(["x"], dict(reversed(list(index.items()))))) for _ in range(3)}
        self.assertEqual(results, {json.dumps({"x": "1.1", "y": "1.0"})})


BASE = f"""# generated
--index-url https://example.invalid/simple
alpha==1.0 \\
    --hash={H1}
beta==2.0 --hash={H1}
gamma==3.0 --hash={H1}
delta==1.0
stable==1.0 --hash={H1} --hash={H2}
"""

CURRENT = f"""
Alpha==1.1 --hash={H1}
beta==1.9 --hash={H1}
gamma==3.0 --hash={H2}
epsilon==0.1
stable==1.0.0 --hash={H2} \\
    --hash={H1}  # reordered
"""


class TestLockfile(unittest.TestCase):
    def test_parse(self):
        pins = parse_lockfile(BASE)
        self.assertEqual(sorted(pins), ["alpha", "beta", "delta", "gamma", "stable"])
        self.assertEqual(pins["alpha"].hashes, (H1,))
        self.assertEqual(pins["alpha"].line, 3)
        self.assertEqual(pins["stable"].hashes, (H1, H2))
        self.assertEqual(pins["delta"].hashes, ())

    def test_parse_errors(self):
        for bad in ["requests>=1.0", "dup==1\ndup==2", "x==1 garbage", "x==not.a.version!"]:
            with self.assertRaises(LockfileParseError, msg=bad):
                parse_lockfile(bad)

    def test_drift_classification(self):
        report = detect_drift(BASE, CURRENT)
        kinds = {e.name: e.kind for e in report.entries}
        self.assertEqual(
            kinds,
            {
                "alpha": "upgraded",
                "beta": "downgraded",
                "delta": "removed",
                "epsilon": "added",
                "gamma": "hash-mismatch",
            },
        )
        self.assertEqual(report.unchanged, ("stable",))
        self.assertEqual([e.name for e in report.entries], sorted(kinds))
        self.assertTrue(report.has_drift)

    def test_hash_mismatch_detection(self):
        report = detect_drift(f"pkg==1.0 --hash={H1}", f"pkg==1.0 --hash={H1} --hash={H2}")
        (entry,) = report.entries
        self.assertEqual(entry.kind, "hash-mismatch")
        self.assertEqual(entry.old_hashes, (H1,))
        self.assertEqual(entry.new_hashes, (H1, H2))
        self.assertFalse(detect_drift(f"pkg==1.0 --hash={H1}", f"pkg==1.0 --hash={H1.upper()}").has_drift)
        # A version change takes precedence over a hash change.
        self.assertEqual(detect_drift(f"pkg==1.0 --hash={H1}", f"pkg==1.0.1 --hash={H2}").entries[0].kind, "upgraded")

    def test_prerelease_ordering_in_drift(self):
        report = detect_drift("pkg==1.0", "pkg==1.0rc1")
        self.assertEqual(report.entries[0].kind, "downgraded")

    def test_render_markdown(self):
        md = render_markdown(detect_drift(BASE, CURRENT))
        expected = (
            "# Lockfile drift report\n"
            "\n"
            "Summary: added 1, removed 1, upgraded 1, downgraded 1, hash-mismatch 1, unchanged 1\n"
            "\n"
            "| Package | Change | Old | New |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | upgraded | 1.0 | 1.1 |\n"
            "| beta | downgraded | 2.0 | 1.9 |\n"
            "| delta | removed | 1.0 | - |\n"
            "| epsilon | added | - | 0.1 |\n"
            "| gamma | hash-mismatch | 3.0 (1 hashes) | 3.0 (1 hashes) |\n"
        )
        self.assertEqual(md, expected)
        self.assertEqual(render_markdown(detect_drift(BASE, BASE)), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_render_json(self):
        report = detect_drift(BASE, CURRENT)
        text = render_json(report)
        self.assertEqual(text, render_json(detect_drift(BASE, CURRENT)))
        data = json.loads(text)
        self.assertTrue(data["has_drift"])
        self.assertEqual([e["name"] for e in data["entries"]], ["alpha", "beta", "delta", "epsilon", "gamma"])
        self.assertEqual(data["summary"]["hash-mismatch"], 1)
        self.assertEqual(data["summary"]["unchanged"], 1)
        gamma = data["entries"][-1]
        self.assertEqual(gamma, {
            "name": "gamma", "kind": "hash-mismatch", "old_version": "3.0", "new_version": "3.0",
            "old_hashes": [H1], "new_hashes": [H2],
        })
        self.assertTrue(text.endswith("}\n"))


if __name__ == "__main__":
    unittest.main()
