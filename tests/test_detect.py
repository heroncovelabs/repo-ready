import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.detect import Classification, detect
from repo_ready.models import FAIL, WARN


def write(root: Path, relpath: str, content: str = "") -> None:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class DetectTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class TestPythonDetection(DetectTestCase):
    def test_empty_repo(self) -> None:
        result = detect(self.root)
        self.assertIsNone(result.python)
        self.assertIsNone(result.node)
        self.assertEqual(result.findings, ())

    def test_pyproject(self) -> None:
        write(self.root, "pyproject.toml", '[project]\nname = "x"\n')
        result = detect(self.root)
        self.assertEqual(result.python, Classification("python", ("pyproject.toml",)))
        self.assertEqual(result.pyproject, {"project": {"name": "x"}})
        self.assertEqual(result.findings, ())

    def test_requirements_lock_only(self) -> None:
        write(self.root, "requirements.lock", "pytest==8.0\n")
        write(self.root, "requirements-dev.lock", "")
        result = detect(self.root)
        self.assertEqual(
            result.python,
            Classification("python", ("requirements-dev.lock", "requirements.lock")),
        )

    def test_pyproject_and_lock(self) -> None:
        write(self.root, "pyproject.toml")
        write(self.root, "requirements.lock")
        self.assertEqual(
            detect(self.root).python.evidence, ("pyproject.toml", "requirements.lock")
        )

    def test_nested_python_project_ignored(self) -> None:
        write(self.root, "sub/pyproject.toml")
        write(self.root, "sub/requirements.lock")
        self.assertIsNone(detect(self.root).python)

    def test_malformed_toml_yields_fail_finding(self) -> None:
        write(self.root, "pyproject.toml", "[project\nname = ")
        result = detect(self.root)
        self.assertEqual(result.python, Classification("python", ("pyproject.toml",)))
        self.assertIsNone(result.pyproject)
        [finding] = result.findings
        self.assertEqual(finding.id, "detect.pyproject_invalid")
        self.assertEqual(finding.severity, FAIL)
        self.assertEqual(finding.evidence, ("pyproject.toml",))

    def test_invalid_utf8_toml_yields_fail_finding(self) -> None:
        (self.root / "pyproject.toml").write_bytes(b"\xff\xfe")
        [finding] = detect(self.root).findings
        self.assertEqual((finding.id, finding.severity), ("detect.pyproject_invalid", FAIL))


class TestNodeDetection(DetectTestCase):
    def test_package_json(self) -> None:
        write(self.root, "package.json", "{}")
        result = detect(self.root)
        self.assertEqual(result.node, Classification("node", ("package.json",)))
        self.assertIsNone(result.typescript)
        self.assertIsNone(result.package_manager)
        self.assertEqual(result.findings, ())

    def test_nested_package_json_ignored(self) -> None:
        write(self.root, "packages/a/package.json", "{}")
        self.assertIsNone(detect(self.root).node)

    def test_malformed_json_yields_fail_finding(self) -> None:
        write(self.root, "package.json", '{"name": ')
        result = detect(self.root)
        self.assertEqual(result.node, Classification("node", ("package.json",)))
        self.assertIsNone(result.package_json)
        [finding] = result.findings
        self.assertEqual(finding.id, "detect.package_json_invalid")
        self.assertEqual(finding.severity, FAIL)
        self.assertEqual(finding.evidence, ("package.json",))

    def test_non_object_json_yields_fail_finding(self) -> None:
        write(self.root, "package.json", "[]")
        [finding] = detect(self.root).findings
        self.assertEqual((finding.id, finding.severity), ("detect.package_json_invalid", FAIL))

    def test_python_and_node(self) -> None:
        write(self.root, "pyproject.toml")
        write(self.root, "package.json", "{}")
        result = detect(self.root)
        self.assertIsNotNone(result.python)
        self.assertIsNotNone(result.node)


class TestTypeScriptDetection(DetectTestCase):
    def test_tsconfig(self) -> None:
        write(self.root, "package.json", "{}")
        write(self.root, "tsconfig.json", "{}")
        self.assertEqual(
            detect(self.root).typescript, Classification("typescript", ("tsconfig.json",))
        )

    def test_typescript_dependency(self) -> None:
        for section in ("dependencies", "devDependencies"):
            with self.subTest(section=section):
                write(self.root, "package.json", json.dumps({section: {"typescript": "^5"}}))
                self.assertEqual(
                    detect(self.root).typescript, Classification("typescript", ("package.json",))
                )

    def test_ts_test_files(self) -> None:
        write(self.root, "package.json", "{}")
        write(self.root, "src/a.test.ts")
        write(self.root, "b.spec.ts")
        write(self.root, "src/c.ts")
        write(self.root, "node_modules/dep/x.test.ts")
        write(self.root, ".cache/y.test.ts")
        write(self.root, "packages/nested/package.json", "{}")
        write(self.root, "packages/nested/z.test.ts")
        self.assertEqual(
            detect(self.root).typescript,
            Classification("typescript", ("b.spec.ts", "src/a.test.ts")),
        )

    def test_all_typescript_evidence(self) -> None:
        write(self.root, "package.json", json.dumps({"devDependencies": {"typescript": "5"}}))
        write(self.root, "tsconfig.json")
        write(self.root, "a.test.ts")
        self.assertEqual(
            detect(self.root).typescript.evidence, ("tsconfig.json", "package.json", "a.test.ts")
        )

    def test_plain_node_is_not_typescript(self) -> None:
        write(self.root, "package.json", json.dumps({"dependencies": {"lodash": "4"}}))
        write(self.root, "index.test.js")
        self.assertIsNone(detect(self.root).typescript)

    def test_typescript_requires_node_project(self) -> None:
        write(self.root, "tsconfig.json", "{}")
        write(self.root, "a.test.ts")
        self.assertIsNone(detect(self.root).typescript)


class TestPackageManagerDetection(DetectTestCase):
    def setUp(self) -> None:
        super().setUp()
        write(self.root, "package.json", "{}")

    def test_pnpm(self) -> None:
        write(self.root, "pnpm-lock.yaml")
        result = detect(self.root)
        self.assertEqual(result.package_manager, Classification("pnpm", ("pnpm-lock.yaml",)))
        self.assertEqual(result.findings, ())

    def test_npm(self) -> None:
        write(self.root, "package-lock.json", "{}")
        self.assertEqual(
            detect(self.root).package_manager, Classification("npm", ("package-lock.json",))
        )

    def test_no_lockfile(self) -> None:
        self.assertIsNone(detect(self.root).package_manager)

    def test_both_lockfiles_are_ambiguous(self) -> None:
        write(self.root, "pnpm-lock.yaml")
        write(self.root, "package-lock.json", "{}")
        result = detect(self.root)
        self.assertIsNone(result.package_manager)
        [finding] = result.findings
        self.assertEqual(finding.id, "detect.lock_manager_ambiguous")
        self.assertEqual(finding.severity, WARN)
        self.assertEqual(finding.evidence, ("package-lock.json", "pnpm-lock.yaml"))


class TestDeterminism(DetectTestCase):
    def test_repeated_detection_is_identical(self) -> None:
        write(self.root, "pyproject.toml", "bad = ")
        write(self.root, "package.json", "{")
        write(self.root, "pnpm-lock.yaml")
        write(self.root, "package-lock.json")
        first = detect(self.root)
        self.assertEqual(first, detect(str(self.root)))
        self.assertEqual(
            [f.id for f in first.findings],
            [
                "detect.lock_manager_ambiguous",
                "detect.package_json_invalid",
                "detect.pyproject_invalid",
            ],
        )


if __name__ == "__main__":
    unittest.main()
