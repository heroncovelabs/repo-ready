import json
import unittest

from repo_ready.lockfile_reconciler_l23_b01 import (
    ADDED,
    DOWNGRADED,
    HASH_MISMATCH,
    REMOVED,
    UPGRADED,
    DriftReport,
    LockfileParseError,
    detect_drift,
    parse_lockfile,
    reconcile_lockfiles,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionError,
    normalize_name,
    parse_specifier_set,
    parse_version,
    resolve,
)


def ok(spec: str, version: str, prereleases: bool | None = None) -> bool:
    return parse_specifier_set(spec).contains(version, prereleases)


class TestVersionParsing(unittest.TestCase):
    def test_components(self) -> None:
        v = parse_version("1!2.3.4rc5.post6.dev7+local.8")
        self.assertEqual(v.epoch, 1)
        self.assertEqual(v.release, (2, 3, 4))
        self.assertEqual(v.pre, ("rc", 5))
        self.assertEqual(v.post, 6)
        self.assertEqual(v.dev, 7)
        self.assertEqual(v.local, ("local", 8))
        self.assertEqual(str(v), "1!2.3.4rc5.post6.dev7+local.8")

    def test_normalised_spellings(self) -> None:
        self.assertEqual(str(parse_version("1.0-alpha.1")), "1.0a1")
        self.assertEqual(str(parse_version("1.0beta")), "1.0b0")
        self.assertEqual(str(parse_version("1.0c2")), "1.0rc2")
        self.assertEqual(str(parse_version("1.0-1")), "1.0.post1")
        self.assertEqual(str(parse_version("v1.0.REV2")), "1.0.post2")
        self.assertEqual(str(parse_version("1.0-dev")), "1.0.dev0")

    def test_invalid(self) -> None:
        for bad in ("", "abc", "1.0.", "1..0", "1.0+", "1.0 2"):
            with self.assertRaises(InvalidVersion, msg=bad):
                parse_version(bad)

    def test_ordering(self) -> None:
        ordered = [
            "1.0.dev0",
            "1.0a1.dev1",
            "1.0a1",
            "1.0b2",
            "1.0rc1",
            "1.0",
            "1.0+abc",
            "1.0+5",
            "1.0.post1.dev0",
            "1.0.post1",
            "1.1",
            "1.10",
            "1!0.1",
        ]
        parsed = [parse_version(v) for v in ordered]
        self.assertEqual(parsed, sorted(reversed(parsed)))
        for a, b in zip(parsed, parsed[1:]):
            self.assertLess(a, b)

    def test_trailing_zeros_equal(self) -> None:
        self.assertEqual(parse_version("1.0"), parse_version("1.0.0"))
        self.assertEqual(hash(parse_version("1")), hash(parse_version("1.0.0")))


class TestSpecifiers(unittest.TestCase):
    def test_basic_operators(self) -> None:
        self.assertTrue(ok("==1.2", "1.2.0"))
        self.assertFalse(ok("==1.2", "1.2.1"))
        self.assertTrue(ok("!=1.2", "1.3"))
        self.assertFalse(ok("!=1.2", "1.2"))
        self.assertTrue(ok(">=1.2", "1.2"))
        self.assertFalse(ok(">1.2", "1.2"))
        self.assertTrue(ok("<=1.2", "1.2"))
        self.assertFalse(ok("<1.2", "1.2"))
        self.assertTrue(ok("<1.2", "1.1.9"))
        self.assertTrue(ok(">=1.0,<2,!=1.5", "1.4"))
        self.assertFalse(ok(">=1.0,<2,!=1.5", "1.5"))
        self.assertTrue(ok("", "9.9"))

    def test_compatible_release(self) -> None:
        self.assertTrue(ok("~=1.4.2", "1.4.2"))
        self.assertTrue(ok("~=1.4.2", "1.4.9"))
        self.assertFalse(ok("~=1.4.2", "1.5.0"))
        self.assertFalse(ok("~=1.4.2", "1.4.1"))
        self.assertTrue(ok("~=1.4", "1.9"))
        self.assertFalse(ok("~=1.4", "2.0"))
        self.assertFalse(ok("~=1.4", "1.3"))
        self.assertTrue(ok("~=2.2.post3", "2.2.post4"))
        self.assertFalse(ok("~=2.2.post3", "2.2"))
        self.assertFalse(ok("~=1!1.4", "1.5"))
        with self.assertRaises(InvalidSpecifier):
            parse_specifier_set("~=1")

    def test_wildcards(self) -> None:
        self.assertTrue(ok("==1.4.*", "1.4.7"))
        self.assertTrue(ok("==1.4.*", "1.4"))
        self.assertFalse(ok("==1.4.*", "1.5"))
        self.assertFalse(ok("!=1.4.*", "1.4.2"))
        self.assertTrue(ok("!=1.4.*", "1.40"))
        with self.assertRaises(InvalidSpecifier):
            parse_specifier_set(">=1.*")

    def test_prerelease_handling(self) -> None:
        self.assertFalse(ok(">=1.0", "2.0a1"))
        self.assertTrue(ok(">=1.0", "2.0a1", prereleases=True))
        self.assertTrue(ok(">=2.0a1", "2.0b1"))
        self.assertFalse(ok("<2.0", "2.0rc1", prereleases=True))
        self.assertTrue(ok("<2.0rc2", "2.0rc1"))
        self.assertFalse(ok(">1.0", "1.0.post1"))
        self.assertTrue(ok(">1.0.post1", "1.0.post2"))

    def test_local_versions(self) -> None:
        self.assertTrue(ok("==1.0", "1.0+cpu"))
        self.assertFalse(ok("==1.0+cuda", "1.0+cpu"))
        self.assertTrue(ok(">=1.0", "1.0+cpu"))
        self.assertTrue(ok("<=1.0", "1.0+cpu"))
        with self.assertRaises(InvalidSpecifier):
            parse_specifier_set(">=1.0+x")

    def test_arbitrary_equality(self) -> None:
        self.assertTrue(ok("===foobar", "foobar"))
        self.assertFalse(ok("===1.0", "1.0.0"))

    def test_invalid_clauses(self) -> None:
        for bad in ("=>1.0", "1.0", ">=", ">=1.0,,<2", "~=x.y"):
            with self.assertRaises(InvalidSpecifier, msg=bad):
                parse_specifier_set(bad)

    def test_filter_sorted_descending(self) -> None:
        spec = parse_specifier_set("~=1.2")
        got = spec.filter(["1.1", "1.3", "1.2", "2.0", "1.10", "1.4b1"])
        self.assertEqual([str(v) for v in got], ["1.10", "1.3", "1.2"])

    def test_normalize_name(self) -> None:
        self.assertEqual(normalize_name("Foo.Bar__baz"), "foo-bar-baz")


INDEX = {
    "app": {"1.0": {"lib-a": ">=1.0", "lib-b": ">=1.0"}},
    "lib-a": {
        "1.0": {"shared": "<2"},
        "2.0": {"shared": ">=2"},
    },
    "lib-b": {
        "1.0": {"shared": "<2"},
    },
    "shared": {"1.0": {}, "1.5": {}, "2.0": {}, "2.1": {}},
}


class TestResolver(unittest.TestCase):
    def test_highest_compatible_transitive(self) -> None:
        index = {
            "web": {"1.0": {"Core_Utils": "~=1.2"}, "2.0": {"core-utils": "~=2.0"}},
            "core-utils": {"1.2": {}, "1.4": {}, "2.0": {}, "2.3": {}, "3.0": {}},
        }
        res = resolve({"web": ">=1"}, index)
        self.assertEqual(res.as_dict(), {"core-utils": "2.3", "web": "2.0"})
        self.assertEqual(res.required_by["core-utils"], ("web",))
        self.assertEqual(res.required_by["web"], ("<root>",))
        res = resolve({"web": "<2"}, index)
        self.assertEqual(res.as_dict(), {"core-utils": "1.4", "web": "1.0"})
        self.assertIn("Core.Utils", res)

    def test_diamond_conflict_backtracks(self) -> None:
        res = resolve({"app": None}, INDEX)
        self.assertEqual(
            res.as_dict(),
            {"app": "1.0", "lib-a": "1.0", "lib-b": "1.0", "shared": "1.5"},
        )

    def test_backtracking_deep_choice(self) -> None:
        index = {
            "a": {"1.0": {"b": "*"}, "2.0": {"b": "*", "c": "==1.0"}},
            "b": {"1.0": {"c": ">=1.0"}, "2.0": {"c": ">=2.0"}},
            "c": {"1.0": {}, "2.0": {}},
        }
        res = resolve({"a": None, "c": "!=1.0"}, index)
        self.assertEqual(res.as_dict(), {"a": "1.0", "b": "2.0", "c": "2.0"})

    def test_unsatisfiable_explains_conflict(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"app": None, "shared": ">=2"}, INDEX)
        conflict = ctx.exception.conflict
        self.assertEqual(conflict.package, "shared")
        message = str(ctx.exception)
        self.assertIn("unsatisfiable", message)
        self.assertIn("lib-b==1.0 requires shared<2", message)
        self.assertIn("<root> requires shared>=2", message)

    def test_missing_package(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"ghost": ">=1"}, INDEX)
        self.assertIn("no versions available", str(ctx.exception))

    def test_prereleases_opt_in(self) -> None:
        index = {"x": {"1.0": {}, "2.0b1": {}}}
        self.assertEqual(resolve({"x": None}, index).as_dict(), {"x": "1.0"})
        self.assertEqual(resolve({"x": None}, index, prereleases=True).as_dict(), {"x": "2.0b1"})
        self.assertEqual(resolve({"x": ">=2.0b1"}, index).as_dict(), {"x": "2.0b1"})

    def test_deterministic(self) -> None:
        first = resolve({"app": None}, INDEX).as_dict()
        for _ in range(5):
            self.assertEqual(resolve({"app": None}, INDEX).as_dict(), first)

    def test_step_limit(self) -> None:
        with self.assertRaises(ResolutionError):
            resolve({"app": None, "shared": ">=2"}, INDEX, max_steps=1)


BASE_LOCK = """\
# generated
--index-url https://example.invalid/simple
alpha==1.0 \\
    --hash=sha256:aaaa \\
    --hash=sha256:bbbb
beta[extra]==2.0 ; python_version >= "3.8"
gamma==3.0.0 --hash=sha256:cccc
delta==1.5
epsilon==0.9  # inline comment
"""

NEW_LOCK = """\
alpha==1.0.0 \\
    --hash=sha256:AAAA \\
    --hash=sha256:dddd
gamma==3.0 --hash=sha256:cccc
delta==1.4
epsilon==1.0
zeta==0.1
"""


class TestLockfileParser(unittest.TestCase):
    def test_parse(self) -> None:
        pins = parse_lockfile(BASE_LOCK)
        self.assertEqual(list(pins), ["alpha", "beta", "delta", "epsilon", "gamma"])
        self.assertEqual(pins["alpha"].hashes, frozenset({"sha256:aaaa", "sha256:bbbb"}))
        self.assertEqual(pins["alpha"].line, 3)
        self.assertEqual(pins["beta"].extras, ("extra",))
        self.assertEqual(pins["beta"].marker, 'python_version >= "3.8"')
        self.assertEqual(pins["epsilon"].version, "0.9")

    def test_rejects_unpinned(self) -> None:
        with self.assertRaises(LockfileParseError) as ctx:
            parse_lockfile("a==1.0\nb>=2.0\n")
        self.assertEqual(ctx.exception.line, 2)

    def test_rejects_duplicates(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lockfile("Foo==1.0\nfoo==1.0\n")

    def test_rejects_bad_version(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lockfile("foo==not.a.version!\n")


class TestDriftDetection(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile_lockfiles(BASE_LOCK, NEW_LOCK)

    def test_classification(self) -> None:
        kinds = {e.name: e.kind for e in self.report.entries}
        self.assertEqual(
            kinds,
            {
                "alpha": HASH_MISMATCH,
                "beta": REMOVED,
                "delta": DOWNGRADED,
                "epsilon": UPGRADED,
                "zeta": ADDED,
            },
        )
        self.assertEqual(self.report.unchanged, ("gamma",))
        self.assertTrue(self.report.has_drift)
        self.assertEqual([e.name for e in self.report.entries], sorted(kinds))

    def test_hash_mismatch_details(self) -> None:
        (entry,) = self.report.by_kind(HASH_MISMATCH)
        self.assertEqual(entry.missing_hashes, ("sha256:bbbb",))
        self.assertEqual(entry.extra_hashes, ("sha256:dddd",))

    def test_hash_only_on_one_side_is_not_mismatch(self) -> None:
        report = detect_drift("a==1.0 --hash=sha256:ab\n", "a==1.0\n")
        self.assertFalse(report.has_drift)

    def test_identical_locks(self) -> None:
        report = reconcile_lockfiles(BASE_LOCK, BASE_LOCK)
        self.assertEqual(report, DriftReport((), report.unchanged))
        self.assertFalse(report.has_drift)

    def test_counts(self) -> None:
        self.assertEqual(
            self.report.counts(),
            {ADDED: 1, REMOVED: 1, UPGRADED: 1, DOWNGRADED: 1, HASH_MISMATCH: 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile_lockfiles(BASE_LOCK, NEW_LOCK)

    def test_markdown(self) -> None:
        expected = (
            "# Lockfile drift report\n"
            "\n"
            "Summary: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch\n"
            "\n"
            "| Package | Change | Baseline | Candidate | Details |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| alpha | hash-mismatch | 1.0 | 1.0.0 | missing `sha256:bbbb`; "
            "unexpected `sha256:dddd` |\n"
            "| beta | removed | 2.0 | — | — |\n"
            "| delta | downgraded | 1.5 | 1.4 | — |\n"
            "| epsilon | upgraded | 0.9 | 1.0 | — |\n"
            "| zeta | added | — | 0.1 | — |\n"
        )
        self.assertEqual(render_markdown(self.report), expected)

    def test_markdown_no_drift(self) -> None:
        self.assertEqual(
            render_markdown(DriftReport(), title="T"), "# T\n\nNo drift detected.\n"
        )

    def test_json(self) -> None:
        text = render_json(self.report)
        self.assertTrue(text.endswith("}\n"))
        data = json.loads(text)
        self.assertEqual([e["name"] for e in data["entries"]], ["alpha", "beta", "delta", "epsilon", "zeta"])
        self.assertEqual(data["summary"]["hash-mismatch"], 1)
        self.assertEqual(data["unchanged"], ["gamma"])
        self.assertEqual(data["entries"][1], {
            "extra_hashes": [],
            "kind": "removed",
            "missing_hashes": [],
            "name": "beta",
            "new_version": None,
            "old_version": "2.0",
        })

    def test_json_deterministic_regardless_of_entry_order(self) -> None:
        shuffled = DriftReport(tuple(reversed(self.report.entries)), self.report.unchanged)
        self.assertEqual(render_json(shuffled), render_json(self.report))
        self.assertEqual(render_markdown(shuffled), render_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
