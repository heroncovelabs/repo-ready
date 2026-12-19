import unittest

from repo_ready.node_eol_package_auditor import (
    DEPRECATED_PACKAGES,
    NodePackageFinding,
    audit_node_packages,
)


def _keys(findings: list[NodePackageFinding]) -> list[tuple[str, str, str]]:
    return [(f.kind, f.package, f.source) for f in findings]


class TestPackageJson(unittest.TestCase):
    def test_clean_manifest_has_no_findings(self) -> None:
        pkg = {"engines": {"node": ">=22"}, "dependencies": {"express": "^4.19.0"}}
        self.assertEqual(audit_node_packages(pkg), [])

    def test_empty_manifest_has_no_findings(self) -> None:
        self.assertEqual(audit_node_packages({}), [])

    def test_every_tracked_package_is_reported(self) -> None:
        deps = {name: "^1.0.0" for name in DEPRECATED_PACKAGES if name != "mkdirp"}
        deps["mkdirp"] = "^0.5.1"
        findings = audit_node_packages({"dependencies": deps})
        self.assertEqual([f.package for f in findings], sorted(DEPRECATED_PACKAGES))
        self.assertTrue(all(f.kind == "deprecated" for f in findings))

    def test_finding_fields(self) -> None:
        [finding] = audit_node_packages({"devDependencies": {"node-sass": "^4.14.1"}})
        self.assertEqual(
            finding,
            NodePackageFinding(
                kind="deprecated",
                package="node-sass",
                source="package.json:devDependencies.node-sass",
                version="^4.14.1",
                reason=DEPRECATED_PACKAGES["node-sass"][0],
                recommendation="replace node-sass with sass (Dart Sass)",
            ),
        )

    def test_all_dependency_fields_are_scanned(self) -> None:
        pkg = {
            "dependencies": {"moment": "^2.29.0"},
            "devDependencies": {"tslint": "^6.1.3"},
            "optionalDependencies": {"request": "^2.88.0"},
            "peerDependencies": {"enzyme": "^3.11.0"},
        }
        self.assertEqual(
            _keys(audit_node_packages(pkg)),
            [
                ("deprecated", "enzyme", "package.json:peerDependencies.enzyme"),
                ("deprecated", "moment", "package.json:dependencies.moment"),
                ("deprecated", "request", "package.json:optionalDependencies.request"),
                ("deprecated", "tslint", "package.json:devDependencies.tslint"),
            ],
        )

    def test_mkdirp_below_one_is_reported(self) -> None:
        for spec in ("^0.5.1", "0.5.6", "~0.3.0", ">=0.5 <1"):
            with self.subTest(spec=spec):
                findings = audit_node_packages({"dependencies": {"mkdirp": spec}})
                self.assertEqual(_keys(findings), [("deprecated", "mkdirp", "package.json:dependencies.mkdirp")])

    def test_mkdirp_one_or_later_is_not_reported(self) -> None:
        for spec in ("^1.0.4", "3.0.1", ">=1", "latest", "*"):
            with self.subTest(spec=spec):
                self.assertEqual(audit_node_packages({"dependencies": {"mkdirp": spec}}), [])

    def test_similar_names_are_not_reported(self) -> None:
        pkg = {"dependencies": {"moment-timezone": "^0.5.0", "requests": "1.0.0", "@babel/eslint-parser": "^7"}}
        self.assertEqual(audit_node_packages(pkg), [])

    def test_npm_alias_is_judged_by_target(self) -> None:
        pkg = {
            "dependencies": {
                "request": "npm:@cypress/request@^3.0.0",
                "dates": "npm:moment@^2.30.1",
            }
        }
        [finding] = audit_node_packages(pkg)
        self.assertEqual(finding.package, "moment")
        self.assertEqual(finding.source, "package.json:dependencies.dates")
        self.assertEqual(finding.version, "^2.30.1")

    def test_malformed_sections_are_ignored(self) -> None:
        pkg = {"dependencies": ["request"], "devDependencies": {"tslint": 6}, "engines": "node 12"}
        self.assertEqual(audit_node_packages(pkg), [])


class TestEngines(unittest.TestCase):
    def _engine(self, spec: str) -> list[NodePackageFinding]:
        return audit_node_packages({"engines": {"node": spec}})

    def test_eol_ranges_are_reported(self) -> None:
        for spec, major in (
            (">=12", 12),
            ("^14 || ^16 || >=18", 14),
            ("18.x", 18),
            (">= 20.0.0", 20),
            ("^23.1.0", 23),
            ("~25.2", 25),
            (">=0.10", 0),
        ):
            with self.subTest(spec=spec):
                [finding] = self._engine(spec)
                self.assertEqual(finding.kind, "eol_engine")
                self.assertEqual(finding.package, "node")
                self.assertEqual(finding.source, "package.json:engines.node")
                self.assertEqual(finding.version, spec)
                self.assertIn(f"Node {major},", finding.reason)
                self.assertIn(">=22", finding.recommendation)

    def test_supported_ranges_are_not_reported(self) -> None:
        for spec in (">=22", "^22.11.0", "24.x", "^24 || ^26", ">=27", "<18 >=22"):
            with self.subTest(spec=spec):
                self.assertEqual(self._engine(spec), [])

    def test_unresolvable_ranges_are_ignored(self) -> None:
        for spec in ("*", "lts/*", "latest", ""):
            with self.subTest(spec=spec):
                self.assertEqual(self._engine(spec), [])

    def test_engine_finding_comes_first(self) -> None:
        pkg = {"dependencies": {"babel-eslint": "^10"}, "engines": {"node": ">=16"}}
        self.assertEqual([f.kind for f in audit_node_packages(pkg)], ["eol_engine", "deprecated"])


class TestLockfile(unittest.TestCase):
    def test_v3_packages_including_transitive(self) -> None:
        lock = {
            "lockfileVersion": 3,
            "packages": {
                "": {"name": "app", "dependencies": {"request": "^2.88.2"}},
                "node_modules/request": {"version": "2.88.2"},
                "node_modules/karma/node_modules/mkdirp": {"version": "0.5.6"},
                "node_modules/mkdirp": {"version": "1.0.4"},
                "node_modules/express": {"version": "4.19.2"},
            },
        }
        self.assertEqual(
            [(f.package, f.source, f.version) for f in audit_node_packages({}, lock_json=lock)],
            [
                ("mkdirp", "package-lock.json:node_modules/karma/node_modules/mkdirp", "0.5.6"),
                ("request", "package-lock.json:node_modules/request", "2.88.2"),
            ],
        )

    def test_v2_prefers_packages_over_legacy_dependencies(self) -> None:
        lock = {
            "lockfileVersion": 2,
            "packages": {"node_modules/tslint": {"version": "6.1.3"}},
            "dependencies": {"tslint": {"version": "6.1.3"}},
        }
        self.assertEqual(
            _keys(audit_node_packages({}, lock_json=lock)),
            [("deprecated", "tslint", "package-lock.json:node_modules/tslint")],
        )

    def test_v1_nested_dependencies(self) -> None:
        lock = {
            "lockfileVersion": 1,
            "dependencies": {
                "querystring": {"version": "0.2.1"},
                "webpack": {
                    "version": "4.46.0",
                    "dependencies": {"mkdirp": {"version": "0.5.5"}},
                },
            },
        }
        self.assertEqual(
            [(f.package, f.source, f.version) for f in audit_node_packages({}, lock_json=lock)],
            [
                ("mkdirp", "package-lock.json:node_modules/webpack/node_modules/mkdirp", "0.5.5"),
                ("querystring", "package-lock.json:node_modules/querystring", "0.2.1"),
            ],
        )

    def test_lock_aliases_are_judged_by_target(self) -> None:
        v3 = {"packages": {"node_modules/request": {"name": "@cypress/request", "version": "3.0.1"}}}
        v1 = {"dependencies": {"request": {"version": "npm:@cypress/request@3.0.1"}}}
        self.assertEqual(audit_node_packages({}, lock_json=v3), [])
        self.assertEqual(audit_node_packages({}, lock_json=v1), [])

    def test_lock_entry_without_version(self) -> None:
        lock = {"packages": {"node_modules/enzyme": {}, "node_modules/mkdirp": None}}
        [finding] = audit_node_packages({}, lock_json=lock)
        self.assertEqual((finding.package, finding.version), ("enzyme", ""))

    def test_manifest_and_lock_findings_are_combined(self) -> None:
        pkg = {"engines": {"node": ">=14"}, "dependencies": {"moment": "^2.29.4"}}
        lock = {"packages": {"node_modules/moment": {"version": "2.29.4"}}}
        self.assertEqual(
            _keys(audit_node_packages(pkg, lock_json=lock)),
            [
                ("eol_engine", "node", "package.json:engines.node"),
                ("deprecated", "moment", "package-lock.json:node_modules/moment"),
                ("deprecated", "moment", "package.json:dependencies.moment"),
            ],
        )


class TestContract(unittest.TestCase):
    def test_output_is_deterministic_regardless_of_key_order(self) -> None:
        names = ["tslint", "request", "enzyme", "moment"]
        forward = {"dependencies": {name: "^1" for name in names}}
        backward = {"dependencies": {name: "^1" for name in reversed(names)}}
        self.assertEqual(audit_node_packages(forward), audit_node_packages(backward))
        self.assertEqual(audit_node_packages(forward), audit_node_packages(forward))

    def test_findings_are_frozen(self) -> None:
        [finding] = audit_node_packages({"dependencies": {"request": "^2"}})
        with self.assertRaises(AttributeError):
            finding.package = "other"  # type: ignore[misc]

    def test_non_mapping_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            audit_node_packages([])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_node_packages({}, lock_json="{}")  # type: ignore[arg-type]

    def test_lock_json_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            audit_node_packages({}, {})  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
