import json
import unittest

from repo_ready.lockfile_reconciler_l23_a01 import (
    DriftEntry,
    DriftReport,
    LockedPin,
    LockfileError,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_a01 import (
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    canonicalize_name,
    resolve,
)


def matches(spec: str, version: str, prereleases: bool | None = None) -> bool:
    return SpecifierSet.parse(spec).contains(Version.parse(version), prereleases)


class TestVersion(unittest.TestCase):
    def test_normalises_alternate_spellings(self) -> None:
        self.assertEqual(str(Version.parse("v1.0-RC1")), "1.0rc1")
        self.assertEqual(str(Version.parse("1.0-alpha.2")), "1.0a2")
        self.assertEqual(str(Version.parse("1.0-1")), "1.0.post1")
        self.assertEqual(str(Version.parse("2!1.0.dev3+Ubuntu-1")), "2!1.0.dev3+ubuntu.1")

    def test_rejects_invalid_versions(self) -> None:
        for text in ("", "abc", "1.0+", "1..0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Version.parse(text)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1.0")), hash(Version.parse("1.0.0")))

    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev1",
            "1.0a1.dev1",
            "1.0a1",
            "1.0b2",
            "1.0rc1",
            "1.0",
            "1.0+abc",
            "1.0+5",
            "1.0.post1.dev1",
            "1.0.post1",
            "1.1",
            "1!0.1",
        ]
        parsed = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_prerelease_flag(self) -> None:
        self.assertTrue(Version.parse("1.0rc1").is_prerelease)
        self.assertTrue(Version.parse("1.0.dev0").is_prerelease)
        self.assertFalse(Version.parse("1.0.post1").is_prerelease)


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        cases = [
            ("==1.2", "1.2.0", True),
            ("==1.2", "1.2.1", False),
            ("==1.2", "1.2+local", True),
            ("==1.2+local", "1.2", False),
            ("!=1.2", "1.2", False),
            ("!=1.2", "1.3", True),
            (">=1.2", "1.2", True),
            (">=1.2", "1.1.9", False),
            ("<=1.2", "1.2", True),
            ("<=1.2", "1.2.1", False),
            (">1.2", "1.2", False),
            (">1.2", "1.2.1", True),
            ("<1.2", "1.1.9", True),
            ("<1.2", "1.2", False),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertEqual(matches(spec, version), expected)

    def test_wildcards(self) -> None:
        self.assertTrue(matches("==1.4.*", "1.4.7"))
        self.assertTrue(matches("==1.4.*", "1.4"))
        self.assertFalse(matches("==1.4.*", "1.5.0"))
        self.assertFalse(matches("!=1.4.*", "1.4.2"))
        self.assertTrue(matches("!=1.4.*", "1.10"))

    def test_compatible_release_two_parts(self) -> None:
        self.assertTrue(matches("~=2.2", "2.2"))
        self.assertTrue(matches("~=2.2", "2.9.1"))
        self.assertFalse(matches("~=2.2", "2.1"))
        self.assertFalse(matches("~=2.2", "3.0"))

    def test_compatible_release_three_parts(self) -> None:
        self.assertTrue(matches("~=1.4.5", "1.4.5"))
        self.assertTrue(matches("~=1.4.5", "1.4.99"))
        self.assertFalse(matches("~=1.4.5", "1.4.4"))
        self.assertFalse(matches("~=1.4.5", "1.5.0"))

    def test_compatible_release_with_prerelease_bound(self) -> None:
        self.assertTrue(matches("~=1.4rc1", "1.4rc2"))
        self.assertTrue(matches("~=1.4rc1", "1.9"))
        self.assertFalse(matches("~=1.4rc1", "2.0"))

    def test_compatible_release_requires_two_parts(self) -> None:
        for text in ("~=1", "~=1.0+local", "~=1.*", ">=1.*", "=>1", "1.0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Specifier.parse(text)

    def test_exclusive_bounds_skip_pre_and_post_releases_of_bound(self) -> None:
        self.assertFalse(matches("<2.0", "2.0rc1", prereleases=True))
        self.assertTrue(matches("<2.0rc2", "2.0rc1"))
        self.assertFalse(matches(">1.0", "1.0.post1"))
        self.assertTrue(matches(">1.0.post1", "1.0.post2"))

    def test_prereleases_need_opt_in(self) -> None:
        self.assertFalse(matches(">=1.0", "2.0b1"))
        self.assertTrue(matches(">=1.0", "2.0b1", prereleases=True))
        self.assertTrue(matches(">=2.0b1", "2.0b2"))

    def test_specifier_set_combines_clauses(self) -> None:
        spec = SpecifierSet.parse(">=1.0, <2, !=1.5")
        self.assertEqual(str(spec), ">=1.0,<2,!=1.5")
        self.assertTrue(spec.contains(Version.parse("1.4")))
        self.assertFalse(spec.contains(Version.parse("1.5")))
        self.assertFalse(spec.contains(Version.parse("2.0")))
        self.assertTrue(SpecifierSet.parse("").contains(Version.parse("9")))


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitive_versions(self) -> None:
        index = {
            "app": {"1.0": {"Lib_A": "~=1.2"}},
            "lib-a": {"1.1": {}, "1.2": {"core": ">=2"}, "1.9": {"core": ">=2,<3"}, "2.0": {}},
            "core": {"1.0": {}, "2.0": {}, "2.5": {}, "3.0": {}},
        }
        result = resolve({"app": ""}, index)
        self.assertEqual(
            {name: str(version) for name, version in result.items()},
            {"app": "1.0", "core": "2.5", "lib-a": "1.9"},
        )
        self.assertEqual(list(result), ["app", "core", "lib-a"])

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "a": {"1.0": {"shared": "<2"}, "2.0": {"shared": ">=2"}},
            "b": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(result["a"], Version.parse("1.0"))
        self.assertEqual(result["b"], Version.parse("1.0"))
        self.assertEqual(result["shared"], Version.parse("1.5"))

    def test_backtracks_when_new_dependency_excludes_existing_pin(self) -> None:
        index = {
            "a": {"1.0": {}, "2.0": {}},
            "b": {"1.0": {"a": "<2"}, "2.0": {"a": "<1"}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(result, {"a": Version.parse("1.0"), "b": Version.parse("1.0")})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"2.0": {"shared": ">=2"}},
            "b": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"a": "", "b": ""}, index)
        conflict = ctx.exception.conflicts[0]
        self.assertEqual(conflict.package, "shared")
        self.assertEqual(
            conflict.constraints,
            ("shared>=2 (required by a 2.0)", "shared<2 (required by b 1.0)"),
        )
        self.assertEqual(
            str(ctx.exception),
            "unable to resolve dependencies:\n"
            "- shared: no version satisfies shared>=2 (required by a 2.0); "
            "shared<2 (required by b 1.0) [available: 1.0, 2.0]",
        )

    def test_conflict_with_selected_pin_is_explained(self) -> None:
        index = {"a": {"2.0": {}}, "b": {"1.0": {"a": "<2"}}}
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"a": "", "b": ""}, index)
        self.assertIn(
            "a: selected 2.0 conflicts with a (any version) (required by root); "
            "a<2 (required by b 1.0) [available: 2.0]",
            str(ctx.exception),
        )

    def test_unknown_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"ghost": ">=1"}, {})
        self.assertIn("ghost: no version satisfies ghost>=1 (required by root) [available: none]",
                      str(ctx.exception))

    def test_prereleases_skipped_unless_allowed(self) -> None:
        index = {"a": {"1.0": {}, "2.0b1": {}}}
        self.assertEqual(resolve({"a": ""}, index)["a"], Version.parse("1.0"))
        self.assertEqual(
            resolve({"a": ""}, index, allow_prereleases=True)["a"], Version.parse("2.0b1")
        )

    def test_canonicalize_name(self) -> None:
        self.assertEqual(canonicalize_name("Foo_Bar.baz"), "foo-bar-baz")


OLD_LOCK = """\
# generated
--index-url https://pypi.org/simple
Requests==2.31.0 \\
    --hash=sha256:aaa \\
    --hash=sha256:bbb
click==8.1.7 --hash=sha256:ccc
idna==3.6 ; python_version >= "3.8"
urllib3[socks]==2.0.0
six==1.16.0
"""

NEW_LOCK = """\
requests==2.31 --hash=sha256:aaa --hash=sha256:bbb
click==8.1.7 --hash=sha256:ddd
idna==3.4
urllib3==2.1.0
attrs==23.2.0
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_markers_and_continuations(self) -> None:
        pins = parse_lockfile(OLD_LOCK)
        self.assertEqual(list(pins), ["requests", "click", "idna", "urllib3", "six"])
        self.assertEqual(
            pins["requests"],
            LockedPin("requests", Version.parse("2.31.0"), frozenset({"sha256:aaa", "sha256:bbb"})),
        )
        self.assertEqual(pins["idna"].version, Version.parse("3.6"))
        self.assertEqual(pins["urllib3"].hashes, frozenset())

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 2: expected an exact"):
            parse_lockfile("a==1\nb>=2\n")

    def test_rejects_duplicate_pin(self) -> None:
        with self.assertRaisesRegex(LockfileError, "duplicate pin for 'foo-bar'"):
            parse_lockfile("foo_bar==1\nFoo-Bar==2\n")

    def test_rejects_invalid_version(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 1: invalid PEP 440 version"):
            parse_lockfile("a==not.a.version\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(OLD_LOCK), parse_lockfile(NEW_LOCK))

    def test_classifies_every_change_kind_sorted_by_name(self) -> None:
        self.assertEqual(
            [(entry.name, entry.change) for entry in self.report.entries],
            [
                ("attrs", "added"),
                ("click", "hash-mismatch"),
                ("idna", "downgraded"),
                ("six", "removed"),
                ("urllib3", "upgraded"),
            ],
        )
        self.assertTrue(self.report.has_drift)

    def test_hash_mismatch_records_both_hash_sets(self) -> None:
        click = self.report.entries[1]
        self.assertEqual(
            click,
            DriftEntry("click", "hash-mismatch", "8.1.7", "8.1.7", ("sha256:ccc",), ("sha256:ddd",)),
        )

    def test_equivalent_versions_with_same_hashes_are_not_drift(self) -> None:
        self.assertNotIn("requests", [entry.name for entry in self.report.entries])

    def test_hashes_ignored_when_one_side_has_none(self) -> None:
        report = detect_drift(parse_lockfile("a==1 --hash=sha256:aaa\n"), parse_lockfile("a==1\n"))
        self.assertFalse(report.has_drift)

    def test_version_change_wins_over_hash_change(self) -> None:
        report = detect_drift(
            parse_lockfile("a==1 --hash=sha256:aaa\n"), parse_lockfile("a==1.1 --hash=sha256:bbb\n")
        )
        self.assertEqual([entry.change for entry in report.entries], ["upgraded"])

    def test_summary_counts(self) -> None:
        self.assertEqual(
            self.report.summary(),
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash-mismatch": 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(OLD_LOCK), parse_lockfile(NEW_LOCK))

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "Summary: added: 1, removed: 1, upgraded: 1, downgraded: 1, hash-mismatch: 1\n"
            "\n"
            "| Package | Change | Old | New |\n"
            "| --- | --- | --- | --- |\n"
            "| attrs | added | - | 23.2.0 |\n"
            "| click | hash-mismatch | 8.1.7 | 8.1.7 |\n"
            "| idna | downgraded | 3.6 | 3.4 |\n"
            "| six | removed | 1.16.0 | - |\n"
            "| urllib3 | upgraded | 2.0.0 | 2.1.0 |\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(
            render_markdown(DriftReport()), "# Lockfile drift report\n\nNo drift detected.\n"
        )

    def test_json_report(self) -> None:
        payload = json.loads(render_json(self.report))
        self.assertTrue(payload["has_drift"])
        self.assertEqual(payload["summary"]["hash-mismatch"], 1)
        self.assertEqual(
            [change["name"] for change in payload["changes"]],
            ["attrs", "click", "idna", "six", "urllib3"],
        )
        self.assertEqual(
            payload["changes"][1],
            {
                "name": "click",
                "change": "hash-mismatch",
                "old_version": "8.1.7",
                "new_version": "8.1.7",
                "old_hashes": ["sha256:ccc"],
                "new_hashes": ["sha256:ddd"],
            },
        )

    def test_rendering_is_deterministic_regardless_of_input_order(self) -> None:
        reordered_old = "\n".join(reversed(OLD_LOCK.replace("\\\n", "").splitlines()))
        other = detect_drift(parse_lockfile(reordered_old), parse_lockfile(NEW_LOCK))
        self.assertEqual(render_json(other), render_json(self.report))
        self.assertEqual(render_markdown(other), render_markdown(self.report))
        self.assertTrue(render_json(self.report).endswith("}\n"))


if __name__ == "__main__":
    unittest.main()
