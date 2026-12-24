import json
import unittest

from repo_ready.lockfile_reconciler_l23_a01 import (
    ADDED,
    DOWNGRADED,
    HASH_MISMATCH,
    REMOVED,
    UNCHANGED,
    UPGRADED,
    parse_lockfile,
    reconcile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_a01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionConflict,
    Specifier,
    SpecifierSet,
    Version,
    resolve,
)

H1 = "a" * 64
H2 = "b" * 64
H3 = "c" * 64


class TestVersion(unittest.TestCase):
    def test_parse_components(self) -> None:
        v = Version.parse("1!2.3.4rc1.post2.dev3+ubuntu.1")
        self.assertEqual(v.epoch, 1)
        self.assertEqual(v.release, (2, 3, 4))
        self.assertEqual(v.pre, ("rc", 1))
        self.assertEqual(v.post, 2)
        self.assertEqual(v.dev, 3)
        self.assertEqual(v.local, ("ubuntu", "1"))

    def test_normalisation(self) -> None:
        self.assertEqual(Version.parse("1.0.0"), Version.parse("1.0"))
        self.assertEqual(Version.parse("1.0-alpha1"), Version.parse("1.0a1"))
        self.assertEqual(Version.parse("1.0-1"), Version.parse("1.0.post1"))
        self.assertEqual(str(Version.parse("1.0-preview2")), "1.0rc2")

    def test_ordering(self) -> None:
        ordered = [
            "1.0.dev0", "1.0a1", "1.0a2.dev1", "1.0a2", "1.0b1", "1.0rc1",
            "1.0", "1.0+local", "1.0.post1.dev0", "1.0.post1", "1.1", "2.0", "1!0.1",
        ]
        parsed = [Version.parse(v) for v in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_invalid(self) -> None:
        for bad in ("", "abc", "1.0-foo", "1..2"):
            with self.assertRaises(InvalidVersion):
                Version.parse(bad)


class TestSpecifiers(unittest.TestCase):
    def check(self, spec: str, yes: list[str], no: list[str]) -> None:
        s = SpecifierSet.parse(spec)
        for v in yes:
            self.assertTrue(s.contains(v, prereleases=True), f"{v} should match {spec}")
        for v in no:
            self.assertFalse(s.contains(v, prereleases=True), f"{v} should not match {spec}")

    def test_basic_operators(self) -> None:
        self.check("==1.2", ["1.2", "1.2.0", "1.2+abc"], ["1.2.1", "1.3"])
        self.check("!=1.2", ["1.2.1", "1.1"], ["1.2.0"])
        self.check(">=1.2,<2", ["1.2", "1.9.9"], ["1.1", "2.0"])
        self.check("<=1.2", ["1.2", "0.9"], ["1.2.1"])
        self.check(">1.2", ["1.2.1", "1.3"], ["1.2", "1.2.post1"])
        self.check("<2.0", ["1.9"], ["2.0", "2.0rc1", "2.0.dev1"])

    def test_wildcards(self) -> None:
        self.check("==1.2.*", ["1.2", "1.2.9"], ["1.3", "1.20"])
        self.check("!=1.2.*", ["1.3"], ["1.2.5"])

    def test_compatible_release(self) -> None:
        self.check("~=1.4.2", ["1.4.2", "1.4.9", "1.4.10.post1"], ["1.4.1", "1.5.0", "2.0"])
        self.check("~=1.4", ["1.4", "1.9", "1.99.1"], ["1.3", "2.0"])
        self.check("~=2.2.0", ["2.2.0", "2.2.7"], ["2.3.0"])
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse("~=1")

    def test_prerelease_excluded_by_default(self) -> None:
        s = SpecifierSet.parse(">=1.0")
        self.assertFalse(s.contains("2.0b1"))
        self.assertTrue(SpecifierSet.parse(">=2.0b1").contains("2.0b2"))
        self.assertEqual([str(v) for v in s.filter(["1.0", "2.0b1", "1.5"])], ["1.5", "1.0"])
        # Fall back to pre-releases when nothing else matches.
        self.assertEqual([str(v) for v in SpecifierSet.parse(">=1.5").filter(["1.0", "2.0b1"])], ["2.0b1"])

    def test_invalid_specifier(self) -> None:
        for bad in (">=", "=>1.0", ">=1.*", "~1.0"):
            with self.assertRaises(InvalidSpecifier):
                SpecifierSet.parse(bad)


class TestResolver(unittest.TestCase):
    def test_highest_compatible_transitive(self) -> None:
        index = {
            "app": {"1.0": {"lib": "~=2.1"}, "1.1": {"lib": "~=2.1", "util": ">=1"}},
            "lib": {"2.0": {}, "2.1": {}, "2.5": {"util": "<3"}, "3.0": {}},
            "util": {"1.0": {}, "2.9": {}, "3.0": {}},
        }
        result = resolve({"app": ""}, index)
        self.assertEqual({k: str(v) for k, v in result.items()}, {"app": "1.1", "lib": "2.5", "util": "2.9"})
        self.assertEqual(list(result), ["app", "lib", "util"])

    def test_diamond_conflict_backtracking(self) -> None:
        # app -> left, right; newest left needs shared>=2, newest right needs shared<2.
        # Resolution must backtrack to an older right that accepts shared>=2.
        index = {
            "app": {"1.0": {"left": ">=1", "right": ">=1"}},
            "left": {"1.0": {"shared": ">=1,<2"}, "2.0": {"shared": ">=2"}},
            "right": {"1.0": {"shared": ">=1"}, "2.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        result = {k: str(v) for k, v in resolve({"app": ">=1"}, index).items()}
        self.assertEqual(result, {"app": "1.0", "left": "2.0", "right": "1.0", "shared": "2.0"})

    def test_diamond_backtracks_on_pinned_clash(self) -> None:
        index = {
            "app": {"1.0": {"a": "*", "b": "*"}},
            "a": {"1.0": {"c": "==1.0"}, "2.0": {"c": "==2.0"}},
            "b": {"1.0": {"c": "==1.0"}},
            "c": {"1.0": {}, "2.0": {}},
        }
        result = {k: str(v) for k, v in resolve({"app": ""}, index).items()}
        self.assertEqual(result, {"a": "1.0", "app": "1.0", "b": "1.0", "c": "1.0"})

    def test_unsatisfiable_explains_conflict(self) -> None:
        index = {
            "left": {"1.0": {"shared": ">=2"}},
            "right": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve({"left": "", "right": ""}, index)
        err = ctx.exception
        self.assertEqual(err.package, "shared")
        message = str(err)
        self.assertIn("cannot resolve shared", message)
        self.assertIn("left 1.0 requires shared>=2", message)
        self.assertIn("right 1.0 requires shared<2", message)

    def test_missing_package(self) -> None:
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve({"Ghost_Pkg": ">=1"}, {})
        self.assertEqual(ctx.exception.package, "ghost-pkg")
        self.assertIn("not found", str(ctx.exception))

    def test_name_normalisation_and_determinism(self) -> None:
        index = {"Foo.Bar": {"1.0": {"baz_qux": ">=1"}}, "BAZ-QUX": {"1.0": {}, "1.2": {}}}
        first = resolve({"foo_bar": ""}, index)
        self.assertEqual(first, resolve({"foo_bar": ""}, index))
        self.assertEqual({k: str(v) for k, v in first.items()}, {"baz-qux": "1.2", "foo-bar": "1.0"})


BASE = f"""\
# generated
--index-url https://example.invalid/simple
Requests==2.31.0 \\
    --hash=sha256:{H1}
idna==3.6 ; python_version >= "3.8" \\
    --hash=sha256:{H1} \\
    --hash=sha256:{H2}
six==1.16.0 --hash=sha256:{H1}
urllib3==2.0.0 --hash=sha256:{H1}
certifi==2024.2.2 --hash=sha256:{H1}
"""

CURRENT = f"""\
requests==2.32.0 --hash=sha256:{H1}
idna==3.6 ; python_version >= "3.8" --hash=sha256:{H2.upper()} --hash=sha256:{H1}
urllib3==1.26.18 --hash=sha256:{H1}
certifi==2024.2.2 --hash=sha256:{H3}
zipp==3.17.0 --hash=sha256:{H1}
"""


class TestLockfileParser(unittest.TestCase):
    def test_parse_entries(self) -> None:
        lock = parse_lockfile(BASE)
        self.assertEqual(lock.errors, [])
        self.assertEqual(sorted(lock.entries), ["certifi", "idna", "requests", "six", "urllib3"])
        idna = lock.entries["idna"]
        self.assertEqual(idna.version, "3.6")
        self.assertEqual(idna.hashes, frozenset({f"sha256:{H1}", f"sha256:{H2}"}))
        self.assertEqual(idna.marker, 'python_version >= "3.8"')
        self.assertEqual(lock.entries["requests"].line, 3)

    def test_errors(self) -> None:
        lock = parse_lockfile("flask>=2\nfoo==1.0\nfoo==1.1\nbar==not-a-version\n")
        self.assertEqual(list(lock.entries), ["foo"])
        self.assertEqual(len(lock.errors), 3)
        self.assertIn("not an exact pin", lock.errors[0])
        self.assertIn("duplicate", lock.errors[1])
        self.assertIn("invalid version", lock.errors[2])


class TestReconcile(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile(BASE, CURRENT)

    def kinds(self) -> dict[str, str]:
        return {e.name: e.kind for e in self.report.entries}

    def test_classification(self) -> None:
        self.assertEqual(
            self.kinds(),
            {
                "certifi": HASH_MISMATCH,
                "idna": UNCHANGED,
                "requests": UPGRADED,
                "six": REMOVED,
                "urllib3": DOWNGRADED,
                "zipp": ADDED,
            },
        )
        self.assertTrue(self.report.has_drift)

    def test_hash_mismatch_detection(self) -> None:
        (entry,) = self.report.by_kind(HASH_MISMATCH)
        self.assertEqual(entry.old_hashes, (f"sha256:{H1}",))
        self.assertEqual(entry.new_hashes, (f"sha256:{H3}",))
        # Losing all hashes is also a mismatch; reordering/case is not.
        dropped = reconcile(f"a==1.0 --hash=sha256:{H1}\n", "a==1.0\n")
        self.assertEqual(dropped.entries[0].kind, HASH_MISMATCH)
        same = reconcile(
            f"a==1.0 --hash=sha256:{H1} --hash=sha256:{H2}\n",
            f"a==1.0.0 --hash=sha256:{H2.upper()} --hash=sha256:{H1}\n",
        )
        self.assertFalse(same.has_drift)

    def test_pep440_version_ordering_used(self) -> None:
        report = reconcile("a==1.10\nb==2.0rc1\n", "a==1.9\nb==2.0\n")
        self.assertEqual([e.kind for e in report.entries], [DOWNGRADED, UPGRADED])

    def test_summary(self) -> None:
        self.assertEqual(
            self.report.summary(),
            {ADDED: 1, REMOVED: 1, UPGRADED: 1, DOWNGRADED: 1, HASH_MISMATCH: 1, UNCHANGED: 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile(BASE, CURRENT)

    def test_markdown(self) -> None:
        expected = (
            "# Lockfile drift report\n"
            "\n"
            "Summary: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch, 1 unchanged\n"
            "\n"
            "| Package | Change | Baseline | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| certifi | hash-mismatch | 2024.2.2 | 2024.2.2 |\n"
            "| requests | upgraded | 2.31.0 | 2.32.0 |\n"
            "| six | removed | 1.16.0 | - |\n"
            "| urllib3 | downgraded | 2.0.0 | 1.26.18 |\n"
            "| zipp | added | - | 3.17.0 |\n"
        )
        self.assertEqual(render_markdown(self.report), expected)

    def test_markdown_include_unchanged_and_empty(self) -> None:
        self.assertIn("| idna | unchanged | 3.6 | 3.6 |", render_markdown(self.report, include_unchanged=True))
        self.assertTrue(render_markdown(reconcile("a==1\n", "a==1\n")).endswith("No drift detected.\n"))

    def test_json_sorted_and_deterministic(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(reconcile(BASE, CURRENT)))
        payload = json.loads(text)
        names = [p["name"] for p in payload["packages"]]
        self.assertEqual(names, sorted(names))
        self.assertEqual(names, ["certifi", "requests", "six", "urllib3", "zipp"])
        self.assertTrue(payload["has_drift"])
        self.assertEqual(payload["packages"][2], {
            "kind": "removed", "name": "six", "new_hashes": [], "new_version": None,
            "old_hashes": [f"sha256:{H1}"], "old_version": "1.16.0",
        })
        full = json.loads(render_json(self.report, include_unchanged=True))
        self.assertEqual(full["packages"][1]["name"], "idna")
        self.assertEqual(full["packages"][1]["kind"], "unchanged")


if __name__ == "__main__":
    unittest.main()
