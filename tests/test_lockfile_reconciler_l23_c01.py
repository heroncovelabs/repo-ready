import json
import unittest

from repo_ready.lockfile_reconciler_l23_c01 import (
    LockfileParseError,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_c01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    parse_requirement,
    resolve,
)

H1 = "a" * 64
H2 = "b" * 64


class TestVersion(unittest.TestCase):
    def test_ordering(self) -> None:
        ordered = ["1.0.dev1", "1.0a1", "1.0a2.dev1", "1.0b1", "1.0rc1", "1.0", "1.0+local", "1.0.post1", "1.1", "1!0.1"]
        parsed = [Version(v) for v in ordered]
        self.assertEqual(sorted(parsed), parsed)

    def test_equality_ignores_trailing_zeros_and_normalizes(self) -> None:
        self.assertEqual(Version("1.0"), Version("1.0.0"))
        self.assertEqual(str(Version("1.0-ALPHA-2")), "1.0a2")
        self.assertEqual(str(Version("2.0-1")), "2.0.post1")

    def test_invalid(self) -> None:
        with self.assertRaises(InvalidVersion):
            Version("not-a-version")


class TestSpecifiers(unittest.TestCase):
    def check(self, spec: str, yes: list[str], no: list[str]) -> None:
        s = SpecifierSet.parse(spec)
        for v in yes:
            self.assertTrue(s.contains(v), f"{v} should match {spec}")
        for v in no:
            self.assertFalse(s.contains(v), f"{v} should not match {spec}")

    def test_basic_operators(self) -> None:
        self.check("==1.2", ["1.2", "1.2.0", "1.2+abc"], ["1.2.1"])
        self.check("!=1.2", ["1.3"], ["1.2.0"])
        self.check(">=1.2,<2", ["1.2", "1.9.9"], ["1.1", "2.0"])
        self.check("<=1.2", ["1.2", "0.9"], ["1.2.1"])
        self.check(">1.2", ["1.2.1"], ["1.2", "1.2.post1"])
        self.check("<2.0", ["1.9"], ["2.0", "2.0a1"])

    def test_compatible_release(self) -> None:
        self.check("~=2.2", ["2.2", "2.3", "2.9.1"], ["2.1", "3.0"])
        self.check("~=1.4.5", ["1.4.5", "1.4.9"], ["1.4.4", "1.5.0"])
        self.check("~=1.4.5a1", ["1.4.5", "1.4.5b1"], ["1.5"])
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse("~=1")

    def test_wildcards(self) -> None:
        self.check("==1.4.*", ["1.4", "1.4.7"], ["1.5"])
        self.check("!=1.4.*", ["1.5"], ["1.4.2"])

    def test_prereleases_excluded_unless_requested(self) -> None:
        s = SpecifierSet.parse(">=1.0")
        self.assertFalse(s.contains("2.0b1"))
        self.assertTrue(s.contains("2.0b1", prereleases=True))
        self.assertTrue(SpecifierSet.parse(">=2.0b1").contains("2.0b2"))

    def test_parse_requirement(self) -> None:
        req = parse_requirement("Foo_Bar[extra] >=1.0, <2 ; python_version>'3'")
        self.assertEqual(req.name, "foo-bar")
        self.assertTrue(req.specifier.contains("1.5"))
        self.assertFalse(req.specifier.contains("2.0"))


class TestResolver(unittest.TestCase):
    def test_highest_compatible_transitive(self) -> None:
        index = {
            "app": {"1.0": ["lib>=1.0"], "2.0": ["lib~=2.1"]},
            "lib": {"1.0": [], "2.0": [], "2.1": ["util<3"], "2.5": ["util<3"], "3.0": []},
            "util": {"1.0": [], "2.9": [], "3.0": []},
        }
        self.assertEqual(resolve(["app"], index), {"app": "2.0", "lib": "2.5", "util": "2.9"})

    def test_diamond_conflict_backtracking(self) -> None:
        # a 2.0 needs shared>=2 while b needs shared<2: solver must backtrack to a 1.0.
        index = {
            "a": {"1.0": ["shared<2"], "2.0": ["shared>=2"]},
            "b": {"1.0": ["shared<2"]},
            "shared": {"1.0": [], "1.5": [], "2.0": []},
        }
        self.assertEqual(resolve(["a", "b"], index), {"a": "1.0", "b": "1.0", "shared": "1.5"})

    def test_backtracking_on_deeper_choice(self) -> None:
        index = {
            "root": {"1.0": ["x", "y"]},
            "x": {"1.0": ["z==1.0"], "2.0": ["z==2.0"]},
            "y": {"1.0": ["z<2"], "2.0": ["z>=3"]},
            "z": {"1.0": [], "2.0": []},
        }
        self.assertEqual(resolve(["root"], index), {"root": "1.0", "x": "1.0", "y": "1.0", "z": "1.0"})

    def test_unsatisfiable_explains(self) -> None:
        index = {
            "a": {"1.0": ["shared>=2"]},
            "b": {"1.0": ["shared<2"]},
            "shared": {"1.0": [], "2.0": []},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["a", "b"], index)
        message = str(ctx.exception)
        self.assertEqual(ctx.exception.package, "shared")
        self.assertIn("a==1.0 requires shared>=2", message)
        self.assertIn("b==1.0 requires shared<2", message)
        self.assertIn("available versions: 2.0, 1.0", message)

    def test_missing_package(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["ghost>=1"], {})
        self.assertIn("(none)", str(ctx.exception))

    def test_deterministic(self) -> None:
        index = {"p": {"1.0": ["q"]}, "q": {"0.1": [], "0.2": []}}
        self.assertEqual(resolve(["p"], index), resolve(["p"], dict(reversed(list(index.items())))))


BASE = f"""# baseline
--index-url https://example.invalid/simple
requests==2.31.0 \\
    --hash=sha256:{H1}
urllib3==2.0.0  # comment
idna==3.4 --hash=sha256:{H1}
six==1.16.0
"""

CURRENT = f"""requests==2.32.0 --hash=sha256:{H1}
urllib3==1.26.18
idna==3.4 --hash=sha256:{H2}
Charset_Normalizer==3.3.2 ; python_version >= "3.8"
"""


class TestLockfile(unittest.TestCase):
    def test_parse(self) -> None:
        pins = parse_lockfile(BASE)
        self.assertEqual(sorted(pins), ["idna", "requests", "six", "urllib3"])
        self.assertEqual(pins["requests"].hashes, frozenset({f"sha256:{H1}"}))
        self.assertEqual(pins["requests"].line, 3)
        self.assertEqual(pins["urllib3"].version, "2.0.0")
        self.assertEqual(parse_lockfile(CURRENT)["charset-normalizer"].version, "3.3.2")

    def test_parse_errors(self) -> None:
        with self.assertRaisesRegex(LockfileParseError, "line 1"):
            parse_lockfile("requests>=2\n")
        with self.assertRaisesRegex(LockfileParseError, "duplicate"):
            parse_lockfile("a==1\nA==2\n")

    def test_classification(self) -> None:
        report = detect_drift(BASE, CURRENT)
        kinds = {e.name: e.kind for e in report.entries}
        self.assertEqual(
            kinds,
            {
                "charset-normalizer": "added",
                "idna": "hash_mismatch",
                "requests": "upgraded",
                "six": "removed",
                "urllib3": "downgraded",
            },
        )
        self.assertEqual([e.name for e in report.entries], sorted(kinds))
        self.assertEqual(report.counts()["hash_mismatch"], 1)

    def test_hash_mismatch_detection(self) -> None:
        report = detect_drift(f"x==1.0 --hash=sha256:{H1}\n", f"x==1.0 --hash=sha256:{H2}\n")
        (entry,) = report.entries
        self.assertEqual(entry.kind, "hash_mismatch")
        self.assertEqual(entry.old_hashes, (f"sha256:{H1}",))
        self.assertEqual(entry.new_hashes, (f"sha256:{H2}",))
        # Hash case and order are irrelevant.
        same = detect_drift(
            f"x==1.0 --hash=sha256:{H1} --hash=sha256:{H2}\n",
            f"x==1.0 --hash=SHA256:{H2.upper()} --hash=sha256:{H1}\n",
        )
        self.assertFalse(same.has_drift)

    def test_no_drift(self) -> None:
        report = detect_drift(BASE, BASE)
        self.assertFalse(report.has_drift)
        self.assertEqual(render_markdown(report), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_markdown_report(self) -> None:
        md = render_markdown(detect_drift(BASE, CURRENT))
        expected = (
            "# Lockfile drift report\n\n"
            "| Kind | Count |\n| --- | ---: |\n"
            "| added | 1 |\n| removed | 1 |\n| upgraded | 1 |\n| downgraded | 1 |\n| hash_mismatch | 1 |\n\n"
            "| Package | Change | Old | New |\n| --- | --- | --- | --- |\n"
            "| charset-normalizer | added | - | 3.3.2 |\n"
            "| idna | hash_mismatch | 3.4 | 3.4 |\n"
            "| requests | upgraded | 2.31.0 | 2.32.0 |\n"
            "| six | removed | 1.16.0 | - |\n"
            "| urllib3 | downgraded | 2.0.0 | 1.26.18 |\n"
        )
        self.assertEqual(md, expected)

    def test_json_report(self) -> None:
        first = render_json(detect_drift(BASE, CURRENT))
        self.assertEqual(first, render_json(detect_drift(BASE, CURRENT)))
        data = json.loads(first)
        self.assertTrue(data["has_drift"])
        self.assertEqual([e["name"] for e in data["entries"]], ["charset-normalizer", "idna", "requests", "six", "urllib3"])
        self.assertEqual(data["summary"]["upgraded"], 1)
        self.assertEqual(data["entries"][3], {
            "name": "six", "kind": "removed", "old_version": "1.16.0", "new_version": None,
            "old_hashes": [], "new_hashes": [],
        })
        self.assertTrue(first.endswith("}\n"))


if __name__ == "__main__":
    unittest.main()
