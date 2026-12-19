import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.workspace_monorepo_scanner import (
    MonorepoScan,
    allowed_paths_template,
    scan_monorepo,
)

UV_ROOT = '[project]\nname = "root"\n\n[tool.uv.workspace]\nmembers = ["packages/*"]\n'
READY_PYPROJECT = (
    '[project]\nname = "{name}"\n\n'
    '[build-system]\nrequires = ["setuptools"]\n\n'
    "[tool.pytest.ini_options]\naddopts = \"-q\"\n"
)


class ScannerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, relpath: str, content: str = "") -> None:
        path = self.root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def write_json(self, relpath: str, data: object) -> None:
        self.write(relpath, json.dumps(data))

    def package(self, scan: MonorepoScan, path: str):
        matches = [p for p in scan.packages if p.path == path]
        self.assertEqual(len(matches), 1, f"expected one package at {path}")
        return matches[0]


class TestPythonWorkspace(ScannerTestCase):
    def test_scores_ready_and_bare_uv_members(self) -> None:
        self.write("pyproject.toml", UV_ROOT)
        self.write("packages/core/pyproject.toml", READY_PYPROJECT.format(name="core"))
        self.write("packages/core/README.md", "# core\n")
        self.write("packages/core/tests/test_core.py")
        self.write("packages/bare/pyproject.toml", '[project]\nname = "bare"\n')

        scan = scan_monorepo(self.root)

        self.assertTrue(scan.is_monorepo)
        self.assertEqual(scan.ecosystems, ("python",))
        core = self.package(scan, "packages/core")
        self.assertEqual(core.ecosystem, "python")
        self.assertEqual(core.name, "core")
        self.assertEqual(core.manifest, "packages/core/pyproject.toml")
        self.assertEqual(core.present, ("build_system", "readme", "test_config", "tests"))
        self.assertEqual(core.missing, ())
        self.assertEqual(core.score, 100)
        self.assertEqual(core.allowed_paths, ("packages/core/**",))
        bare = self.package(scan, "packages/bare")
        self.assertEqual(bare.present, ())
        self.assertEqual(bare.score, 0)
        self.assertEqual(scan.score, 50)

    def test_pytest_ini_and_suffix_test_files_count(self) -> None:
        self.write("pyproject.toml", UV_ROOT)
        self.write("packages/a/pyproject.toml", '[project]\nname = "a"\n')
        self.write("packages/a/pytest.ini", "[pytest]\n")
        self.write("packages/a/src/a/thing_test.py")

        package = self.package(scan_monorepo(self.root), "packages/a")

        self.assertEqual(package.present, ("test_config", "tests"))
        self.assertEqual(package.missing, ("build_system", "readme"))
        self.assertEqual(package.score, 50)

    def test_malformed_member_manifest_is_tolerated(self) -> None:
        self.write("pyproject.toml", UV_ROOT)
        self.write("packages/a/pyproject.toml", "[project\nname=")
        self.write("packages/a/tests/test_a.py")

        package = self.package(scan_monorepo(self.root), "packages/a")

        self.assertEqual(package.name, "a")
        self.assertEqual(package.present, ("tests",))


class TestNodeWorkspace(ScannerTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("pnpm-workspace.yaml", "packages:\n  - 'packages/*'\n")

    def test_typescript_package_is_fully_ready(self) -> None:
        self.write_json(
            "packages/web/package.json",
            {"name": "@acme/web", "scripts": {"test": "vitest run"}},
        )
        self.write("packages/web/tsconfig.json", "{}")
        self.write("packages/web/README.md")
        self.write("packages/web/src/app.test.ts")

        web = self.package(scan_monorepo(self.root), "packages/web")

        self.assertEqual(web.ecosystem, "typescript")
        self.assertEqual(web.name, "@acme/web")
        self.assertEqual(web.present, ("readme", "test_script", "tests", "tsconfig"))
        self.assertEqual(web.score, 100)

    def test_typescript_dependency_without_tsconfig(self) -> None:
        self.write_json(
            "packages/lib/package.json",
            {"name": "lib", "devDependencies": {"typescript": "^5.0.0"}},
        )
        self.write("packages/lib/__tests__/lib.ts")

        lib = self.package(scan_monorepo(self.root), "packages/lib")

        self.assertEqual(lib.ecosystem, "typescript")
        self.assertEqual(lib.present, ("tests",))
        self.assertEqual(lib.missing, ("readme", "test_script", "tsconfig"))
        self.assertEqual(lib.score, 25)

    def test_plain_javascript_and_npm_default_test_script(self) -> None:
        default_script = 'echo "Error: no test specified" && exit 1'
        self.write_json(
            "packages/js/package.json", {"name": "js", "scripts": {"test": default_script}}
        )
        self.write("packages/js/index.js")

        js = self.package(scan_monorepo(self.root), "packages/js")

        self.assertEqual(js.ecosystem, "javascript")
        self.assertEqual(js.missing, ("readme", "test_script", "tests"))
        self.assertEqual(js.score, 0)

    def test_ignores_tests_in_node_modules(self) -> None:
        self.write_json("packages/a/package.json", {"name": "a"})
        self.write("packages/a/node_modules/dep/dep.test.js")
        self.write("packages/a/dist/a.spec.js")

        a = self.package(scan_monorepo(self.root), "packages/a")

        self.assertIn("tests", a.missing)


class TestGoWorkspace(ScannerTestCase):
    def test_go_work_modules(self) -> None:
        self.write("go.work", "go 1.22\n\nuse (\n\t./svc/api\n\t./svc/worker\n)\n")
        self.write("svc/api/go.mod", "module example.com/api\n\ngo 1.22\n")
        self.write("svc/api/README.md")
        self.write("svc/api/handler_test.go")
        self.write("svc/worker/go.mod", "module example.com/worker\n")
        self.write("svc/worker/vendor/x/x_test.go")

        scan = scan_monorepo(self.root)

        self.assertEqual(scan.ecosystems, ("go",))
        api = self.package(scan, "svc/api")
        self.assertEqual(api.name, "example.com/api")
        self.assertEqual(api.present, ("go_directive", "readme", "tests"))
        self.assertEqual(api.score, 100)
        worker = self.package(scan, "svc/worker")
        self.assertEqual(worker.missing, ("go_directive", "readme", "tests"))
        self.assertEqual(worker.allowed_paths, ("svc/worker/**",))


class TestMixedAndEdgeCases(ScannerTestCase):
    def test_mixed_ecosystems_sorted_by_path(self) -> None:
        self.write("pyproject.toml", UV_ROOT)
        self.write("packages/py/pyproject.toml", '[project]\nname = "py"\n')
        self.write_json("package.json", {"workspaces": ["apps/*"]})
        self.write_json("apps/ui/package.json", {"name": "ui"})
        self.write("apps/ui/tsconfig.json", "{}")
        self.write("go.work", "use ./tools/cli\n")
        self.write("tools/cli/go.mod", "module cli\n")

        scan = scan_monorepo(self.root)

        self.assertEqual(
            [(p.path, p.ecosystem) for p in scan.packages],
            [("apps/ui", "typescript"), ("packages/py", "python"), ("tools/cli", "go")],
        )
        self.assertEqual(scan.ecosystems, ("go", "python", "typescript"))

    def test_root_member_excludes_nested_member_files(self) -> None:
        self.write(
            "pyproject.toml",
            '[project]\nname = "root"\n\n[tool.uv.workspace]\nmembers = [".", "libs/*"]\n',
        )
        self.write("libs/sub/pyproject.toml", '[project]\nname = "sub"\n')
        self.write("libs/sub/tests/test_sub.py")

        scan = scan_monorepo(self.root)

        root = self.package(scan, ".")
        self.assertIn("tests", root.missing)
        self.assertEqual(root.allowed_paths, ("**",))
        self.assertIn("tests", self.package(scan, "libs/sub").present)

    def test_single_package_is_not_monorepo(self) -> None:
        self.write("pyproject.toml", UV_ROOT)
        self.write("packages/only/pyproject.toml", '[project]\nname = "only"\n')

        scan = scan_monorepo(self.root)

        self.assertFalse(scan.is_monorepo)
        self.assertEqual(len(scan.packages), 1)

    def test_empty_repository(self) -> None:
        scan = scan_monorepo(self.root)

        self.assertEqual(scan.packages, ())
        self.assertFalse(scan.is_monorepo)
        self.assertEqual(scan.score, 0)
        self.assertEqual(
            scan.to_dict(),
            {"is_monorepo": False, "ecosystems": [], "score": 0, "packages": []},
        )

    def test_rust_members_are_ignored(self) -> None:
        self.write("Cargo.toml", '[workspace]\nmembers = ["crates/a"]\n')
        self.write("crates/a/Cargo.toml", '[package]\nname = "a"\n')

        self.assertEqual(scan_monorepo(self.root).packages, ())

    def test_does_not_follow_directory_symlinks(self) -> None:
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        Path(outside.name, "test_outside.py").write_text("", encoding="utf-8")
        self.write("pyproject.toml", UV_ROOT)
        self.write("packages/a/pyproject.toml", '[project]\nname = "a"\n')
        try:
            os.symlink(outside.name, self.root / "packages/a/linked", target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported")

        package = self.package(scan_monorepo(self.root), "packages/a")

        self.assertIn("tests", package.missing)

    def test_to_dict_is_json_serializable_and_deterministic(self) -> None:
        self.write("pnpm-workspace.yaml", "packages: [apps/*]\n")
        for name in ("b", "a"):
            self.write_json(f"apps/{name}/package.json", {"name": name})
            self.write(f"apps/{name}/{name}.test.js")

        first = json.dumps(scan_monorepo(self.root).to_dict(), sort_keys=True)
        second = json.dumps(scan_monorepo(self.root).to_dict(), sort_keys=True)

        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertTrue(data["is_monorepo"])
        self.assertEqual([p["path"] for p in data["packages"]], ["apps/a", "apps/b"])
        self.assertEqual(data["packages"][0]["allowed_paths"], ["apps/a/**"])


class TestAllowedPathsTemplate(unittest.TestCase):
    def test_templates(self) -> None:
        self.assertEqual(allowed_paths_template("."), ("**",))
        self.assertEqual(allowed_paths_template("pkgs/a"), ("pkgs/a/**",))


if __name__ == "__main__":
    unittest.main()
