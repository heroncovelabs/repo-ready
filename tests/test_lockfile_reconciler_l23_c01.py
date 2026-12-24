import json
import unittest

from repo_ready.lockfile_reconciler_l23_c01 import (
    DriftKind,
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
    Specifier,
    SpecifierSet,
    Version,
    parse_requirement,
    resolve,
)

SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64


def satisfies(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(Version.parse(version))


def versions(resolution: dict[str, Version]) -> dict[str, str]:
    return {name: str(version) for name, version in resolution.items()}


class TestVersion(unittest.TestCase):
    def test_parse_segments(self) -> None:
        version = Version.parse("1!2.3.4rc5.post6.dev7+ubuntu.1")
        self.assertEqual(version.epoch, 1)
        self.assertEqual(version.release, (2, 3, 4))
        self.assertEqual(version.pre, ("rc", 5))
        self.assertEqual(version.post, 6)
        self.assertEqual(version.dev, 7)
        self.assertEqual(version.local, ("ubuntu", 1))

    def test_normalises_spellings(self) -> None:
        self.assertEqual(str(Version.parse("V1.0-Alpha.2")), "1.0a2")
        self.assertEqual(str(Version.parse("1.0-1")), "1.0.post1")
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1.0")), hash(Version.parse("1.0.0")))

    def test_invalid(self) -> None:
        for text in ("", "abc", "1.0.", "1..0", "1.0+"):
            with self.subTest(text=text), self.assertRaises(InvalidVersion):
                Version.parse(text)

    def test_ordering(self) -> None:
        ordered = [
            "1.0.dev0",
            "1.0a1",
            "1.0a2.dev1",
            "1.0a2",
            "1.0b1",
            "1.0rc1",
            "1.0",
            "1.0+local",
            "1.0+5",
            "1.0.post1.dev0",
            "1.0.post1",
            "1.1",
            "1.10",
            "1!0.1",
        ]
        parsed = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)


class TestSpecifier(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        cases = [
            ("==1.2", "1.2.0", True),
            ("==1.2", "1.2.1", False),
            ("==1.2.*", "1.2.9", True),
            ("==1.2.*", "1.3", False),
            ("!=1.2.*", "1.3", True),
            ("!=1.2", "1.2", False),
            (">=1.2", "1.2", True),
            (">=1.2", "1.1.9", False),
            ("<=1.2", "1.2", True),
            ("<=1.2", "1.2.1", False),
            (">1.2", "1.2.1", True),
            (">1.2", "1.2", False),
            (">1.2", "1.2.post1", False),
            ("<1.2", "1.1.9", True),
            ("<1.2", "1.2", False),
            ("==1.2", "1.2+local", True),
            ("==1.2+local", "1.2", False),
            (">=1.0,<2.0,!=1.5", "1.5", False),
            (">=1.0,<2.0,!=1.5", "1.6", True),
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
            ("~=1.4.5", "1.4.99", True),
            ("~=1.4.5", "1.5.0", False),
            ("~=1.4.5", "1.4.4", False),
            ("~=1.4.5.0", "1.4.5.3", True),
            ("~=1.4.5.0", "1.4.6", False),
            ("~=2.2.post3", "2.2.post4", True),
            ("~=2.2.post3", "2.2", False),
            ("~=1!1.0", "1.0", False),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertIs(satisfies(spec, version), expected)

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse("~=1")

    def test_prereleases_excluded_unless_requested(self) -> None:
        self.assertFalse(satisfies(">=1.0", "2.0b1"))
        self.assertTrue(satisfies(">=2.0b1", "2.0b2"))
        self.assertFalse(satisfies("<2.0", "2.0rc1"))
        self.assertTrue(SpecifierSet.parse(">=1.0").contains(Version.parse("2.0b1"), prereleases=True))

    def test_invalid_specifiers(self) -> None:
        for text in ("1.0", "=>1.0", ">=1.*", ">=1.0+local", "==abc"):
            with self.subTest(text=text), self.assertRaises(InvalidSpecifier):
                Specifier.parse(text)

    def test_parse_requirement(self) -> None:
        name, specifiers = parse_requirement("Zope.Interface >=5.0, <6")
        self.assertEqual(name, "zope-interface")
        self.assertEqual(str(specifiers), ">=5.0,<6")
        self.assertEqual(str(parse_requirement("six")[1]), "")


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitively(self) -> None:
        index = {
            "app": {"1.0": {"lib": "~=2.1"}, "2.0": {"lib": ">=3"}},
            "lib": {"2.0": {}, "2.1": {"util": "<2"}, "2.5": {"util": "<2"}, "3.0": {}},
            "util": {"1.0": {}, "1.9": {}, "2.0": {}},
        }
        result = resolve({"app": "<2"}, index)
        self.assertEqual(versions(result), {"app": "1.0", "lib": "2.5", "util": "1.9"})
        self.assertEqual(list(result), ["app", "lib", "util"])

    def test_accepts_requirement_strings_and_normalises_names(self) -> None:
        index = {"Foo_Bar": {"1.0": {"BAZ": ""}}, "baz": {"0.1": {}}}
        self.assertEqual(versions(resolve(["foo.bar"], index)), {"baz": "0.1", "foo-bar": "1.0"})

    def test_diamond_conflict_backtracks(self) -> None:
        # Newest a (2.0) needs shared>=2 but b only works with shared<2,
        # so the resolver must fall back to a 1.0.
        index = {
            "a": {"1.0": {"shared": "<2"}, "2.0": {"shared": ">=2"}},
            "b": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(versions(result), {"a": "1.0", "b": "1.0", "shared": "1.5"})

    def test_backtracks_when_dependency_clashes_with_existing_pin(self) -> None:
        index = {
            "a": {"1.0": {}, "2.0": {}},
            "z": {"1.0": {"a": "<2"}, "2.0": {"a": ">=3"}},
        }
        self.assertEqual(versions(resolve({"a": "", "z": ""}, index)), {"a": "1.0", "z": "1.0"})

    def test_cycles_terminate(self) -> None:
        index = {"a": {"1.0": {"b": ""}}, "b": {"1.0": {"a": "==1.0"}}}
        self.assertEqual(versions(resolve(["a"], index)), {"a": "1.0", "b": "1.0"})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": {"shared": ">=2"}},
            "b": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"a": "", "b": ""}, index)
        self.assertEqual(ctx.exception.conflict.package, "shared")
        self.assertEqual(
            str(ctx.exception),
            "cannot resolve 'shared': no version satisfies all constraints\n"
            "  - a 1.0 requires shared>=2\n"
            "  - b 1.0 requires shared<2\n"
            "  available versions: 1.0, 2.0",
        )

    def test_missing_package_explained(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"ghost": ">=1"}, {})
        self.assertIn("<root> requires ghost>=1", str(ctx.exception))
        self.assertIn("available versions: none", str(ctx.exception))


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_comments_and_markers(self) -> None:
        text = (
            "# generated\n"
            "--index-url https://example.invalid/simple\n"
            "\n"
            "Requests[socks]==2.31.0 \\\n"
            f"    --hash={SHA_A} \\\n"
            f"    --hash={SHA_B}\n"
            "six==1.16.0 ; python_version < '4'  # trailing comment\n"
        )
        pins = parse_lockfile(text)
        self.assertEqual(list(pins), ["requests", "six"])
        self.assertEqual(pins["requests"].version, Version.parse("2.31.0"))
        self.assertEqual(pins["requests"].hashes, frozenset({SHA_A, SHA_B}))
        self.assertEqual(pins["six"].hashes, frozenset())

    def test_rejects_unpinned_and_duplicates(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 2"):
            parse_lockfile("a==1.0\nb>=2.0\n")
        with self.assertRaisesRegex(LockfileError, "duplicate"):
            parse_lockfile("Foo==1.0\nfoo==1.1\n")
        with self.assertRaisesRegex(LockfileError, "line 1"):
            parse_lockfile("a==not-a-version\n")


class TestDetectDrift(unittest.TestCase):
    BASELINE = (
        f"alpha==1.0 --hash={SHA_A}\n"
        "beta==2.0\n"
        "gamma==3.0\n"
        f"delta==4.0 --hash={SHA_A}\n"
        "same==1.0\n"
    )
    CURRENT = (
        f"delta==4.0.0 --hash={SHA_B}\n"
        "beta==2.1\n"
        "gamma==2.9\n"
        "epsilon==0.1\n"
        "same==1.0.0\n"
    )

    def report(self):
        return detect_drift(parse_lockfile(self.BASELINE), parse_lockfile(self.CURRENT))

    def test_classifies_changes_sorted_by_name(self) -> None:
        kinds = [(entry.name, entry.kind) for entry in self.report().entries]
        self.assertEqual(
            kinds,
            [
                ("alpha", DriftKind.REMOVED),
                ("beta", DriftKind.UPGRADED),
                ("delta", DriftKind.HASH_MISMATCH),
                ("epsilon", DriftKind.ADDED),
                ("gamma", DriftKind.DOWNGRADED),
            ],
        )

    def test_hash_mismatch_requires_hashes_on_both_sides(self) -> None:
        self.assertFalse(detect_drift(parse_lockfile("a==1.0\n"), parse_lockfile(f"a==1.0 --hash={SHA_A}\n")).has_drift)
        same = parse_lockfile(f"a==1.0 --hash={SHA_A} --hash={SHA_B}\n")
        self.assertFalse(detect_drift(same, same).has_drift)
        partial = parse_lockfile(f"a==1.0 --hash={SHA_A}\n")
        self.assertEqual(detect_drift(same, partial).entries[0].kind, DriftKind.HASH_MISMATCH)

    def test_version_change_wins_over_hash_change(self) -> None:
        old = parse_lockfile(f"a==1.0 --hash={SHA_A}\n")
        new = parse_lockfile(f"a==1.1 --hash={SHA_B}\n")
        self.assertEqual(detect_drift(old, new).entries[0].kind, DriftKind.UPGRADED)

    def test_counts(self) -> None:
        self.assertEqual(
            self.report().counts(),
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash-mismatch": 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(TestDetectDrift.BASELINE), parse_lockfile(TestDetectDrift.CURRENT))

    def test_markdown(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "Summary: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch\n"
            "\n"
            "| Package | Change | Baseline | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | removed | `1.0` | - |\n"
            "| beta | upgraded | `2.0` | `2.1` |\n"
            "| delta | hash-mismatch | `4.0` | `4.0.0` |\n"
            "| epsilon | added | - | `0.1` |\n"
            "| gamma | downgraded | `3.0` | `2.9` |\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(
            render_markdown(detect_drift({}, {})),
            "# Lockfile drift report\n\nNo drift detected.\n",
        )

    def test_json(self) -> None:
        rendered = render_json(self.report)
        payload = json.loads(rendered)
        self.assertTrue(payload["has_drift"])
        self.assertEqual(payload["summary"]["hash-mismatch"], 1)
        self.assertEqual([entry["name"] for entry in payload["entries"]], ["alpha", "beta", "delta", "epsilon", "gamma"])
        self.assertEqual(
            payload["entries"][2],
            {
                "name": "delta",
                "kind": "hash-mismatch",
                "old_version": "4.0",
                "new_version": "4.0.0",
                "old_hashes": [SHA_A],
                "new_hashes": [SHA_B],
            },
        )
        self.assertTrue(rendered.endswith("}\n"))

    def test_rendering_is_deterministic_regardless_of_input_order(self) -> None:
        shuffled = "\n".join(reversed(TestDetectDrift.CURRENT.splitlines()))
        other = detect_drift(parse_lockfile(TestDetectDrift.BASELINE), parse_lockfile(shuffled))
        self.assertEqual(render_json(other), render_json(self.report))
        self.assertEqual(render_markdown(other), render_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
