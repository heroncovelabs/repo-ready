import json
import unittest

from repo_ready.lockfile_reconciler_l23_d01 import (
    DriftReport,
    LockedPin,
    LockfileError,
    PinDrift,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_d01 import (
    Conflict,
    Requirement,
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    canonicalize_name,
    resolve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64
HASH_C = "sha256:" + "c" * 64


def satisfies(spec: str, version: str, prereleases: bool | None = None) -> bool:
    return SpecifierSet.parse(spec).contains(Version.parse(version), prereleases)


class TestVersion(unittest.TestCase):
    def test_parse_and_normalise(self) -> None:
        self.assertEqual(str(Version.parse("1!2.0-ALPHA.1.post2.dev3+Ubuntu-1")), "1!2.0a1.post2.dev3+ubuntu.1")
        self.assertEqual(str(Version.parse("v1.0-1")), "1.0.post1")
        self.assertEqual(str(Version.parse("1.0c1")), "1.0rc1")

    def test_invalid_version_rejected(self) -> None:
        for text in ("", "abc", "1.0.x", "1..0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Version.parse(text)

    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev0",
            "1.0a1",
            "1.0a2.dev1",
            "1.0a2",
            "1.0b1",
            "1.0rc1",
            "1.0",
            "1.0+abc",
            "1.0+5",
            "1.0.post1.dev0",
            "1.0.post1",
            "1.1",
            "1!0.1",
        ]
        versions = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("2")), hash(Version.parse("2.0.0")))

    def test_canonicalize_name(self) -> None:
        self.assertEqual(canonicalize_name("Foo__Bar.baz"), "foo-bar-baz")


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        cases = [
            (">=1.2", "1.2", True),
            (">=1.2", "1.1.9", False),
            ("<=1.2", "1.2.0", True),
            ("<=1.2", "1.2.1", False),
            (">1.2", "1.2.1", True),
            (">1.2", "1.2", False),
            ("<1.2", "1.1", True),
            ("<1.2", "1.2", False),
            ("==1.2", "1.2.0", True),
            ("==1.2", "1.2+local", True),
            ("==1.2+local", "1.2", False),
            ("!=1.2", "1.2", False),
            ("!=1.2", "1.3", True),
            ("==1.2.*", "1.2.9", True),
            ("==1.2.*", "1.3", False),
            ("!=1.2.*", "1.3", True),
            (">=1.0,<2.0,!=1.5", "1.5", False),
            (">=1.0,<2.0,!=1.5", "1.6", True),
            ("", "0.1", True),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertIs(satisfies(spec, version), expected)

    def test_compatible_release(self) -> None:
        cases = [
            ("~=2.2", "2.2", True),
            ("~=2.2", "2.9", True),
            ("~=2.2", "3.0", False),
            ("~=2.2", "2.1", False),
            ("~=1.4.5", "1.4.5", True),
            ("~=1.4.5", "1.4.9", True),
            ("~=1.4.5", "1.5.0", False),
            ("~=1.4.5", "1.4.4", False),
            ("~=2.2.post3", "2.2.post3", True),
            ("~=2.2.post3", "2.2", False),
            ("~=2.2.post3", "2.9", True),
            ("~=1!2.2", "2.5", False),
            ("~=1!2.2", "1!2.5", True),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertIs(satisfies(spec, version), expected)

    def test_compatible_release_needs_two_segments(self) -> None:
        with self.assertRaises(ValueError):
            Specifier.parse("~=1")

    def test_invalid_specifiers_rejected(self) -> None:
        for text in (">=1.*", "==1.0a1.*", "=>1.0", "==", ">=not-a-version"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Specifier.parse(text)

    def test_prerelease_policy(self) -> None:
        self.assertFalse(satisfies(">=1.0", "2.0rc1"))
        self.assertTrue(satisfies(">=1.0", "2.0rc1", prereleases=True))
        self.assertTrue(satisfies(">=2.0b1", "2.0rc1"))

    def test_exclusive_bounds_exclude_pre_and_post_of_target(self) -> None:
        self.assertFalse(satisfies("<2.0", "2.0rc1", prereleases=True))
        self.assertTrue(satisfies("<2.0rc2", "2.0rc1"))
        self.assertFalse(satisfies(">1.0", "1.0.post1"))
        self.assertTrue(satisfies(">1.0.post1", "1.0.post2"))

    def test_requirement_parse(self) -> None:
        req = Requirement.parse("Django_Rest >= 3.0, <4")
        self.assertEqual(req.name, "django-rest")
        self.assertEqual(str(req), "django-rest>=3.0,<4")
        with self.assertRaises(ValueError):
            Requirement.parse(">=1.0")


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitive_versions(self) -> None:
        index = {
            "app": {"1.0": ["lib~=1.2"], "2.0": ["lib>=2"]},
            "lib": {"1.1": [], "1.2": ["util"], "1.9": ["util<3"], "2.0": []},
            "util": {"2.0": [], "2.5": [], "3.0": [], "3.1rc1": []},
        }
        result = resolve(["app<2"], index)
        self.assertEqual(list(result), ["app", "lib", "util"])
        self.assertEqual({name: str(version) for name, version in result.items()},
                         {"app": "1.0", "lib": "1.9", "util": "2.5"})

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "a": {"1.0": ["c<2"], "2.0": ["c>=2"]},
            "b": {"1.0": ["c~=1.0"]},
            "c": {"1.0": [], "1.5": [], "2.0": []},
        }
        result = resolve(["a", "b"], index)
        self.assertEqual(result, {"a": Version.parse("1.0"), "b": Version.parse("1.0"),
                                  "c": Version.parse("1.5")})

    def test_backtracks_when_dependency_clashes_with_existing_pin(self) -> None:
        index = {
            "a": {"1.0": [], "2.0": []},
            "b": {"1.0": ["a<2"], "2.0": ["a<1"]},
        }
        result = resolve(["a", "b"], index)
        self.assertEqual({name: str(version) for name, version in result.items()},
                         {"a": "1.0", "b": "1.0"})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": ["c>=2"]},
            "b": {"1.0": ["c<2"]},
            "c": {"1.0": [], "2.0": []},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["a", "b"], index)
        self.assertEqual(
            ctx.exception.conflicts,
            (Conflict("c", (("a 1.0", ">=2"), ("b 1.0", "<2")), ("2.0", "1.0")),),
        )
        self.assertEqual(
            str(ctx.exception),
            "unable to resolve requirements:\n"
            "  - c: no version satisfies >=2 (required by a 1.0), <2 (required by b 1.0);"
            " available: 2.0, 1.0",
        )

    def test_missing_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["ghost>=1"], {})
        self.assertIn("ghost: no version satisfies >=1 (required by root); available: none",
                      str(ctx.exception))

    def test_names_are_canonicalised(self) -> None:
        result = resolve(["My_Pkg"], {"my.pkg": {"1.0": ["Other-Lib"]}, "other_lib": {"0.1": []}})
        self.assertEqual(list(result), ["my-pkg", "other-lib"])

    def test_duplicate_versions_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve(["a"], {"a": {"1.0": [], "1.0.0": []}})

    def test_resolution_is_deterministic(self) -> None:
        index = {"z": {"1.0": ["y"]}, "y": {"1.0": [], "2.0": []}, "x": {"3.0": ["y<2"]}}
        first = resolve(["z", "x"], index)
        self.assertEqual(resolve(["x", "z"], index), first)
        self.assertEqual(list(first), ["x", "y", "z"])


LOCK_BASELINE = f"""\
# generated by pip-compile
--index-url https://pypi.org/simple

Requests==2.31.0 \\
    --hash={HASH_A} \\
    --hash={HASH_B}
idna==3.6 ; python_version >= "3.8"  # via requests
certifi==2024.2.2 --hash={HASH_A}
urllib3==2.2.0
charset_normalizer==3.3.2
"""

LOCK_CURRENT = f"""\
requests==2.31.0 \\
    --hash={HASH_A} \\
    --hash={HASH_C}
idna==3.7
certifi==2024.2.2 --hash={HASH_A}
urllib3==1.26.18
rich==13.7.0
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_markers(self) -> None:
        pins = parse_lockfile(LOCK_BASELINE)
        self.assertEqual(sorted(pins), ["certifi", "charset-normalizer", "idna", "requests", "urllib3"])
        self.assertEqual(pins["requests"], LockedPin("requests", "2.31.0", frozenset({HASH_A, HASH_B})))
        self.assertEqual(pins["idna"], LockedPin("idna", "3.6"))
        self.assertEqual(pins["certifi"].hashes, frozenset({HASH_A}))

    def test_rejects_non_exact_pin_with_line_number(self) -> None:
        with self.assertRaises(LockfileError) as ctx:
            parse_lockfile("a==1.0\n\nb>=2.0\n")
        self.assertEqual(ctx.exception.line_number, 3)

    def test_rejects_invalid_version_and_duplicates(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lockfile("a==not.a.version\n")
        with self.assertRaises(LockfileError):
            parse_lockfile("Foo==1.0\nfoo==1.1\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(LOCK_BASELINE), parse_lockfile(LOCK_CURRENT))

    def test_classifies_every_change_sorted_by_name(self) -> None:
        self.assertEqual(
            [(c.name, c.kind, c.old_version, c.new_version) for c in self.report.changes],
            [
                ("charset-normalizer", "removed", "3.3.2", None),
                ("idna", "upgraded", "3.6", "3.7"),
                ("requests", "hash_mismatch", "2.31.0", "2.31.0"),
                ("rich", "added", None, "13.7.0"),
                ("urllib3", "downgraded", "2.2.0", "1.26.18"),
            ],
        )
        self.assertEqual(self.report.unchanged, 1)
        self.assertTrue(self.report.has_drift)

    def test_hash_mismatch_records_both_hash_sets(self) -> None:
        change = next(c for c in self.report.changes if c.kind == "hash_mismatch")
        self.assertEqual(change.old_hashes, (HASH_A, HASH_B))
        self.assertEqual(change.new_hashes, (HASH_A, HASH_C))

    def test_hash_only_compared_when_both_sides_have_hashes(self) -> None:
        report = detect_drift({"a": LockedPin("a", "1.0", frozenset({HASH_A}))},
                              {"a": LockedPin("a", "1.0")})
        self.assertFalse(report.has_drift)

    def test_equivalent_versions_are_unchanged(self) -> None:
        report = detect_drift(parse_lockfile("a==1.0\n"), parse_lockfile("a==1.0.0\n"))
        self.assertEqual(report, DriftReport((), 1))

    def test_version_comparison_is_pep440_not_lexical(self) -> None:
        report = detect_drift(parse_lockfile("a==1.9\nb==2.0\n"), parse_lockfile("a==1.10\nb==2.0rc1\n"))
        self.assertEqual([c.kind for c in report.changes], ["upgraded", "downgraded"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = DriftReport(
            changes=(
                PinDrift("beta", "upgraded", "1.0", "2.0"),
                PinDrift("alpha", "hash_mismatch", "1.0", "1.0", (HASH_A,), (HASH_B,)),
                PinDrift("gamma", "added", None, "0.1"),
            ),
            unchanged=4,
        )

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_markdown(detect_drift(parse_lockfile(LOCK_BASELINE), parse_lockfile(LOCK_CURRENT))),
            "# Lockfile drift report\n"
            "\n"
            "| Change | Count |\n"
            "| --- | ---: |\n"
            "| added | 1 |\n"
            "| removed | 1 |\n"
            "| upgraded | 1 |\n"
            "| downgraded | 1 |\n"
            "| hash_mismatch | 1 |\n"
            "| unchanged | 1 |\n"
            "\n"
            "| Package | Change | Baseline | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| charset-normalizer | removed | 3.3.2 | - |\n"
            "| idna | upgraded | 3.6 | 3.7 |\n"
            "| requests | hash_mismatch | 2.31.0 | 2.31.0 |\n"
            "| rich | added | - | 13.7.0 |\n"
            "| urllib3 | downgraded | 2.2.0 | 1.26.18 |\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(
            render_markdown(DriftReport(unchanged=3)),
            "# Lockfile drift report\n\nNo drift detected (3 pins unchanged).\n",
        )

    def test_renderers_sort_by_package_name(self) -> None:
        markdown_rows = render_markdown(self.report).splitlines()[-3:]
        self.assertEqual(
            markdown_rows,
            [
                "| alpha | hash_mismatch | 1.0 | 1.0 |",
                "| beta | upgraded | 1.0 | 2.0 |",
                "| gamma | added | - | 0.1 |",
            ],
        )
        payload = json.loads(render_json(self.report))
        self.assertEqual([c["name"] for c in payload["changes"]], ["alpha", "beta", "gamma"])

    def test_json_report(self) -> None:
        payload = json.loads(render_json(self.report))
        self.assertEqual(
            payload["summary"],
            {"added": 1, "removed": 0, "upgraded": 1, "downgraded": 0, "hash_mismatch": 1,
             "unchanged": 4},
        )
        self.assertTrue(payload["has_drift"])
        self.assertEqual(
            payload["changes"][0],
            {"name": "alpha", "change": "hash_mismatch", "old_version": "1.0", "new_version": "1.0",
             "old_hashes": [HASH_A], "new_hashes": [HASH_B]},
        )
        self.assertEqual(payload["changes"][2]["old_version"], None)

    def test_json_is_deterministic_and_key_sorted(self) -> None:
        reordered = DriftReport(tuple(reversed(self.report.changes)), 4)
        text = render_json(self.report)
        self.assertEqual(render_json(reordered), text)
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(list(json.loads(text)), ["changes", "has_drift", "summary"])


if __name__ == "__main__":
    unittest.main()
