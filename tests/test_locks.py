import ast
import json
import os
import socket
import subprocess
import tempfile
import textwrap
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from repo_ready import locks
from repo_ready.locks import check_locks, check_node_locks, check_python_locks
from repo_ready.models import FAIL, PASS, WARN, Finding

PYPROJECT = """\
[project]
name = "demo"
version = "1.0"
dependencies = [
    "Requests[socks]>=2.28,<3; python_version >= '3.8'",
    "Typing_Extensions (>=4.0)",
    "click",
]
"""

LOCK = """\
# generated lock
requests==2.31.0 \\
    --hash=sha256:aaaa
typing-extensions==4.9.0  # inline comment
click==8.1.7 ; python_version >= "3.8"
"""

PACKAGE_JSON = json.dumps(
    {
        "name": "web",
        "dependencies": {"left-pad": "^1.3.0", "@scope/util": "2.0.0"},
        "devDependencies": {"typescript": "~5.4.0"},
    }
)

PNPM_LOCK = """\
lockfileVersion: '9.0'

settings:
  autoInstallPeers: true

importers:

  .:
    dependencies:
      '@scope/util':
        specifier: 2.0.0
        version: 2.0.0
      left-pad:
        specifier: ^1.3.0
        version: 1.3.0
    devDependencies:
      typescript:
        specifier: ~5.4.0
        version: 5.4.5

packages:

  left-pad@1.3.0:
    resolution: {integrity: sha512-abc}
    engines: {node: '>=8'}
    cpu: [x64]
"""


def package_lock(root: object = None, **extra: object) -> str:
    if root is None:
        root = {
            "name": "web",
            "dependencies": {"left-pad": "^1.3.0", "@scope/util": "2.0.0"},
            "devDependencies": {"typescript": "~5.4.0"},
        }
    return json.dumps({"lockfileVersion": 3, "packages": {"": root}, **extra})


class LockTestCase(unittest.TestCase):
    def repo(self, files: dict[str, str]) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name, content in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        return root

    def assertOnly(self, findings: tuple[Finding, ...], finding_id: str, severity: str) -> None:
        self.assertTrue(findings)
        self.assertEqual({(f.id, f.severity) for f in findings}, {(finding_id, severity)}, findings)


class TestPythonLocks(LockTestCase):
    def test_no_python_project(self) -> None:
        self.assertEqual(check_python_locks(self.repo({"README.md": "x"})), ())

    def test_lock_missing(self) -> None:
        findings = check_python_locks(self.repo({"pyproject.toml": PYPROJECT}))
        self.assertOnly(findings, "dependency.lock_missing", WARN)
        self.assertEqual(findings[0].evidence, ("pyproject.toml",))

    def test_consistent_project_passes(self) -> None:
        root = self.repo({"pyproject.toml": PYPROJECT, "requirements.lock": LOCK})
        findings = check_python_locks(root)
        self.assertOnly(findings, "dependency.lock_ok", PASS)
        self.assertEqual(findings[0].evidence, ("pyproject.toml", "requirements.lock"))

    def test_lock_without_pyproject_is_validated(self) -> None:
        findings = check_python_locks(self.repo({"requirements-dev.lock": "pytest>=8\n"}))
        self.assertOnly(findings, "dependency.lock_unpinned", FAIL)

    def test_rejects_non_exact_entries(self) -> None:
        cases = {
            "-e .": "editable install",
            "--editable ./pkg": "editable install",
            "./local/pkg": "local path",
            "../wheels/demo-1.0-py3-none-any.whl": "local path",
            "demo-1.0.tar.gz": "local path",
            "git+https://example.com/demo.git#egg=demo": "direct URL or VCS reference",
            "https://example.com/demo-1.0.tar.gz": "direct URL or VCS reference",
            "demo @ file:///tmp/demo": "direct URL or VCS reference",
            "demo>=1.0": "open range",
            "demo~=1.0": "open range",
            "demo>1": "open range",
            "demo<2": "open range",
            "demo==1.0,<2": "open range",
            "demo==1.*": "wildcard version",
            "demo": "unversioned requirement",
            "-r base.lock": "unresolved -r/-c reference",
            "--requirement=base.lock": "unresolved -r/-c reference",
            "-c constraints.txt": "unresolved -r/-c reference",
            "--constraint constraints.txt": "unresolved -r/-c reference",
        }
        for line, reason in cases.items():
            with self.subTest(line=line):
                root = self.repo({"requirements.lock": f"ok==1.0\n{line}\n"})
                findings = check_python_locks(root)
                self.assertOnly(findings, "dependency.lock_unpinned", FAIL)
                self.assertIn(f"requirements.lock:2: {reason}", findings[0].message)
                self.assertIn("is not an exact '==' pin", findings[0].message)

    def test_global_options_are_ignored(self) -> None:
        lock = "--index-url https://pypi.org/simple\n--require-hashes\ndemo==1.0\n"
        findings = check_python_locks(self.repo({"requirements.lock": lock}))
        self.assertOnly(findings, "dependency.lock_ok", PASS)

    def test_pep503_duplicate_pins(self) -> None:
        root = self.repo({"requirements.lock": "Foo_Bar==1.0\nfoo.bar==1.0\n"})
        findings = check_python_locks(root)
        self.assertOnly(findings, "dependency.lock_duplicate", WARN)
        self.assertIn("'foo-bar'", findings[0].message)

    def test_pep503_conflicting_pins(self) -> None:
        root = self.repo({"requirements.lock": "Foo-Bar==1.0\nFOO__bar==2.0\n"})
        findings = check_python_locks(root)
        self.assertOnly(findings, "dependency.lock_conflict", FAIL)
        self.assertIn("1.0, 2.0", findings[0].message)

    def test_conflicting_pins_across_lock_files(self) -> None:
        root = self.repo(
            {"requirements.lock": "demo==1.0\n", "requirements-dev.lock": "Demo==1.1\n"}
        )
        findings = check_python_locks(root)
        self.assertOnly(findings, "dependency.lock_conflict", FAIL)
        self.assertEqual(findings[0].evidence, ("requirements-dev.lock", "requirements.lock"))

    def test_same_pin_across_lock_files_passes(self) -> None:
        root = self.repo(
            {"requirements.lock": "demo==1.0\n", "requirements-dev.lock": "demo==1.0\n"}
        )
        self.assertOnly(check_python_locks(root), "dependency.lock_ok", PASS)

    def test_pyproject_dependency_missing_from_lock(self) -> None:
        lock = "requests==2.31.0\ntyping-extensions==4.9.0\n"
        findings = check_python_locks(self.repo({"pyproject.toml": PYPROJECT, "requirements.lock": lock}))
        self.assertOnly(findings, "dependency.lock_inconsistent", FAIL)
        self.assertIn("'click' is not pinned", findings[0].message)

    def test_pyproject_dependency_conflicts_with_lock(self) -> None:
        lock = "requests==3.0.0\ntyping_extensions==3.10.0\nclick==8.1.7\n"
        findings = check_python_locks(self.repo({"pyproject.toml": PYPROJECT, "requirements.lock": lock}))
        self.assertOnly(findings, "dependency.lock_inconsistent", FAIL)
        self.assertEqual(len(findings), 2)
        self.assertIn("requests==3.0.0", findings[0].message)
        self.assertIn("typing-extensions==3.10.0", findings[1].message)

    def test_specifier_evaluation(self) -> None:
        cases = [
            ("1.4.2", "~=1.4", True),
            ("2.0", "~=1.4", False),
            ("1.0", "==1.0.0", True),
            ("1.2.3", "==1.2.*", True),
            ("1.3.0", "!=1.2.*", True),
            ("2.0rc1", ">=2.0", False),
            ("2.0.post1", ">2.0", True),
            ("1.0", ">=1.0,!=1.0", False),
            ("1.0", "", True),
            ("1.0+local", ">=1.0", None),
        ]
        for version, specifier, expected in cases:
            with self.subTest(version=version, specifier=specifier):
                self.assertIs(locks._satisfies(version, specifier), expected)

    def test_invalid_pyproject(self) -> None:
        root = self.repo({"pyproject.toml": "[project\n", "requirements.lock": "demo==1.0\n"})
        self.assertOnly(check_python_locks(root), "dependency.manifest_invalid", WARN)


class TestPackageLock(LockTestCase):
    def check(self, lock: str, manifest: str = PACKAGE_JSON) -> tuple[Finding, ...]:
        return check_node_locks(self.repo({"package.json": manifest, "package-lock.json": lock}))

    def test_no_node_project(self) -> None:
        self.assertEqual(check_node_locks(self.repo({"README.md": "x"})), ())

    def test_lock_missing(self) -> None:
        findings = check_node_locks(self.repo({"package.json": PACKAGE_JSON}))
        self.assertOnly(findings, "dependency.lock_missing", WARN)
        self.assertEqual(findings[0].evidence, ("package.json",))

    def test_consistent_lock_passes(self) -> None:
        findings = self.check(package_lock())
        self.assertOnly(findings, "dependency.lock_ok", PASS)
        self.assertEqual(findings[0].evidence, ("package-lock.json", "package.json"))

    def test_missing_conflicting_and_undeclared_entries(self) -> None:
        lock = package_lock(
            {
                "dependencies": {"left-pad": "^1.2.0", "extra": "1.0.0"},
                "devDependencies": {"typescript": "~5.4.0"},
            }
        )
        findings = self.check(lock)
        self.assertOnly(findings, "dependency.lock_inconsistent", FAIL)
        messages = [f.message for f in findings]
        self.assertEqual(len(messages), 3)
        self.assertTrue(any("'@scope/util' declared as '2.0.0' but missing" in m for m in messages))
        self.assertTrue(any("'extra' locked as '1.0.0' but not declared" in m for m in messages))
        self.assertTrue(any("'left-pad' declared as '^1.3.0' but locked as '^1.2.0'" in m for m in messages))

    def test_dev_dependency_section_mismatch(self) -> None:
        lock = package_lock(
            {"dependencies": {"left-pad": "^1.3.0", "@scope/util": "2.0.0", "typescript": "~5.4.0"}}
        )
        findings = self.check(lock)
        self.assertOnly(findings, "dependency.lock_inconsistent", FAIL)
        self.assertEqual(len(findings), 2)

    def test_malformed_locks(self) -> None:
        cases = {
            "invalid json": "{not json",
            "not an object": "[]",
            "no root entry": json.dumps({"lockfileVersion": 3, "packages": {}}),
            "root not object": json.dumps({"packages": {"": []}}),
            "dependencies not object": package_lock({"dependencies": ["left-pad"]}),
            "specifier not string": package_lock({"dependencies": {"left-pad": 1}}),
        }
        for label, lock in cases.items():
            with self.subTest(label=label):
                findings = self.check(lock)
                self.assertOnly(findings, "dependency.lock_inconsistent", FAIL)
                self.assertIn("malformed lock", findings[0].message)

    def test_lockfile_v1_top_level_dependencies(self) -> None:
        deps = {
            "left-pad": {"version": "1.3.0"},
            "@scope/util": {"version": "2.0.0"},
            "typescript": {"version": "5.4.5", "dev": True},
        }
        self.assertOnly(
            self.check(json.dumps({"lockfileVersion": 1, "dependencies": deps})),
            "dependency.lock_ok",
            PASS,
        )
        broken = {"left-pad": {"version": "1.3.0"}, "@scope/util": {"version": "2.0.1"}}
        findings = self.check(json.dumps({"lockfileVersion": 1, "dependencies": broken}))
        self.assertOnly(findings, "dependency.lock_inconsistent", FAIL)
        self.assertEqual(len(findings), 2)

    def test_invalid_package_json(self) -> None:
        manifest = json.dumps({"dependencies": {"left-pad": 1}})
        self.assertOnly(self.check(package_lock(), manifest), "dependency.manifest_invalid", WARN)


class TestPnpmLock(LockTestCase):
    def check(self, lock: str, manifest: str = PACKAGE_JSON) -> tuple[Finding, ...]:
        return check_node_locks(self.repo({"package.json": manifest, "pnpm-lock.yaml": lock}))

    def test_consistent_lock_passes(self) -> None:
        findings = self.check(PNPM_LOCK)
        self.assertOnly(findings, "dependency.lock_ok", PASS)
        self.assertEqual(findings[0].evidence, ("package.json", "pnpm-lock.yaml"))

    def test_conflicting_and_missing_specifiers(self) -> None:
        lock = PNPM_LOCK.replace("specifier: ^1.3.0", "specifier: ^1.2.0").replace(
            "    devDependencies:\n      typescript:\n        specifier: ~5.4.0\n        version: 5.4.5\n",
            "",
        )
        findings = self.check(lock)
        self.assertOnly(findings, "dependency.lock_inconsistent", FAIL)
        messages = [f.message for f in findings]
        self.assertEqual(len(messages), 2)
        self.assertTrue(any("'left-pad' declared as '^1.3.0' but locked as '^1.2.0'" in m for m in messages))
        self.assertTrue(any("'typescript' declared as '~5.4.0' but missing" in m for m in messages))

    def test_missing_root_importer(self) -> None:
        lock = "lockfileVersion: '9.0'\n\nimporters:\n\n  packages/a:\n    dependencies: {}\n"
        findings = self.check(lock)
        self.assertOnly(findings, "dependency.lock_inconsistent", FAIL)
        self.assertIn("no root '.' importer", findings[0].message)

    def test_root_importer_optional_without_declared_dependencies(self) -> None:
        lock = "lockfileVersion: '9.0'\n\nimporters:\n\n  .: {}\n"
        self.assertOnly(self.check(lock, json.dumps({"name": "x"})), "dependency.lock_ok", PASS)
        lock = "lockfileVersion: '9.0'\n"
        self.assertOnly(self.check(lock, json.dumps({"name": "x"})), "dependency.lock_ok", PASS)

    def test_unsupported_or_ambiguous_shapes_warn(self) -> None:
        cases = {
            "missing lockfileVersion": PNPM_LOCK.replace("lockfileVersion: '9.0'\n", ""),
            "old lockfileVersion": "lockfileVersion: 5.4\nspecifiers:\n  left-pad: ^1.3.0\n",
            "single-project shape": (
                "lockfileVersion: '6.0'\ndependencies:\n  left-pad:\n"
                "    specifier: ^1.3.0\n    version: 1.3.0\n"
            ),
            "flow mapping": PNPM_LOCK.replace(
                "      typescript:\n        specifier: ~5.4.0\n        version: 5.4.5\n",
                "      typescript: {specifier: ~5.4.0, version: 5.4.5}\n",
            ),
            "anchor": PNPM_LOCK.replace("specifier: ~5.4.0", "specifier: &ts ~5.4.0"),
            "block sequence": PNPM_LOCK.replace("  .:\n", "  .:\n    - item\n"),
            "multiple documents": "---\n" + PNPM_LOCK,
            "tabs": PNPM_LOCK.replace("      left-pad:", "\t    left-pad:"),
            "duplicate key": PNPM_LOCK.replace("settings:", "importers:"),
            "inconsistent indentation": PNPM_LOCK.replace(
                "        version: 1.3.0", "         version: 1.3.0"
            ),
            "missing specifier": PNPM_LOCK.replace("specifier: ~5.4.0", "spec: ~5.4.0"),
            "folded scalar": PNPM_LOCK.replace("specifier: ~5.4.0", "specifier: >-"),
            "escaped string": PNPM_LOCK.replace("specifier: ~5.4.0", 'specifier: "~5.4\\u0030"'),
        }
        for label, lock in cases.items():
            with self.subTest(label=label):
                findings = self.check(lock)
                self.assertOnly(findings, "dependency.lock_unsupported", WARN)
                self.assertIn("pnpm-lock.yaml", findings[0].evidence)

    def test_both_lock_files_are_checked(self) -> None:
        root = self.repo(
            {
                "package.json": PACKAGE_JSON,
                "package-lock.json": package_lock(),
                "pnpm-lock.yaml": PNPM_LOCK.replace("^1.3.0", "^1.0.0"),
            }
        )
        findings = check_node_locks(root)
        self.assertOnly(findings, "dependency.lock_inconsistent", FAIL)
        self.assertEqual(findings[0].evidence, ("package.json", "pnpm-lock.yaml"))


class TestDeterminismAndSafety(LockTestCase):
    FILES = {
        "pyproject.toml": PYPROJECT,
        "requirements.lock": "requests==3.0\n-e .\nZ==1\nz==2\n",
        "package.json": PACKAGE_JSON,
        "package-lock.json": package_lock({"dependencies": {"left-pad": "^1.0.0"}}),
        "pnpm-lock.yaml": PNPM_LOCK.replace("~5.4.0", "~5.3.0"),
    }

    def test_deterministic_sorted_findings(self) -> None:
        first = check_locks(self.repo(self.FILES))
        second = check_locks(self.repo(dict(reversed(list(self.FILES.items())))))
        self.assertEqual(first, second)
        self.assertEqual(list(first), sorted(first, key=Finding.sort_key))
        self.assertGreater(len({f.id for f in first}), 2)

    def test_repo_relative_posix_evidence(self) -> None:
        nested = {f"packages/web/{name}": content for name, content in self.FILES.items()}
        root = self.repo(nested)
        findings = check_locks(root, "packages/web")
        self.assertTrue(findings)
        for finding in findings:
            self.assertNotIn(str(root), finding.message)
            for path in finding.evidence:
                self.assertTrue(path.startswith("packages/web/"), path)
                self.assertNotIn("\\", path)
                self.assertFalse(os.path.isabs(path))
        with self.assertRaises(ValueError):
            check_locks(root, "../outside")

    def test_no_subprocess_package_manager_or_network(self) -> None:
        forbidden = AssertionError("lock checks must stay static")
        targets = [
            (subprocess, "Popen"),
            (subprocess, "run"),
            (subprocess, "call"),
            (subprocess, "check_output"),
            (os, "system"),
            (os, "popen"),
            (socket, "socket"),
            (socket, "create_connection"),
            (urllib.request, "urlopen"),
        ]
        root = self.repo(self.FILES)
        with mock.patch("shutil.which", side_effect=forbidden):
            patches = [mock.patch.object(module, name, side_effect=forbidden) for module, name in targets]
            for patch in patches:
                patch.start()
                self.addCleanup(patch.stop)
            self.assertTrue(check_locks(root))

    def test_module_imports_are_stdlib_parsers_only(self) -> None:
        tree = ast.parse(Path(locks.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module.split(".")[0] if node.level == 0 else ".")
        self.assertEqual(
            imported,
            {"__future__", "collections", "json", "operator", "pathlib", "re", "tomllib", "."},
        )


if __name__ == "__main__":
    unittest.main()
