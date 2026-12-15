import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from repo_ready.detect import Classification, Detection, detect


def write(root: Path, relpath: str, content: str = "") -> None:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class DetectTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class TestDetectionFields(DetectTestCase):
    def test_go_and_rust_default_to_none(self) -> None:
        detection = Detection()
        self.assertIsNone(detection.go)
        self.assertIsNone(detection.rust)

    def test_empty_repo(self) -> None:
        result = detect(self.root)
        self.assertIsNone(result.go)
        self.assertIsNone(result.rust)
        self.assertEqual(result.findings, ())


class TestGoDetection(DetectTestCase):
    def test_go_mod_only(self) -> None:
        write(self.root, "go.mod", "module example.com/x\n")
        result = detect(self.root)
        self.assertEqual(result.go, Classification("go", ("go.mod",)))
        self.assertIsNone(result.rust)
        self.assertEqual(result.findings, ())

    def test_go_mod_and_go_sum(self) -> None:
        write(self.root, "go.mod", "module example.com/x\n")
        write(self.root, "go.sum")
        self.assertEqual(detect(self.root).go, Classification("go", ("go.mod", "go.sum")))

    def test_go_sum_without_go_mod_is_not_go(self) -> None:
        write(self.root, "go.sum")
        self.assertIsNone(detect(self.root).go)

    def test_go_mod_directory_is_not_go(self) -> None:
        (self.root / "go.mod").mkdir()
        self.assertIsNone(detect(self.root).go)

    def test_nested_go_module_ignored(self) -> None:
        write(self.root, "services/api/go.mod", "module example.com/api\n")
        write(self.root, "services/api/go.sum")
        self.assertIsNone(detect(self.root).go)

    def test_root_go_ignores_nested_go_sum(self) -> None:
        write(self.root, "go.mod")
        write(self.root, "tools/go.mod")
        write(self.root, "tools/go.sum")
        self.assertEqual(detect(self.root).go, Classification("go", ("go.mod",)))


class TestRustDetection(DetectTestCase):
    def test_cargo_toml_only(self) -> None:
        write(self.root, "Cargo.toml", '[package]\nname = "x"\n')
        result = detect(self.root)
        self.assertEqual(result.rust, Classification("rust", ("Cargo.toml",)))
        self.assertIsNone(result.go)
        self.assertEqual(result.findings, ())

    def test_cargo_toml_and_lock(self) -> None:
        write(self.root, "Cargo.toml")
        write(self.root, "Cargo.lock")
        self.assertEqual(
            detect(self.root).rust, Classification("rust", ("Cargo.toml", "Cargo.lock"))
        )

    def test_cargo_lock_without_manifest_is_not_rust(self) -> None:
        write(self.root, "Cargo.lock")
        self.assertIsNone(detect(self.root).rust)

    def test_malformed_cargo_toml_still_detected_without_findings(self) -> None:
        write(self.root, "Cargo.toml", "[package\nname = ")
        result = detect(self.root)
        self.assertEqual(result.rust, Classification("rust", ("Cargo.toml",)))
        self.assertEqual(result.findings, ())

    def test_nested_crate_ignored(self) -> None:
        write(self.root, "crates/core/Cargo.toml")
        write(self.root, "crates/core/Cargo.lock")
        self.assertIsNone(detect(self.root).rust)

    def test_root_rust_ignores_nested_cargo_lock(self) -> None:
        write(self.root, "Cargo.toml")
        write(self.root, "crates/core/Cargo.toml")
        write(self.root, "crates/core/Cargo.lock")
        self.assertEqual(detect(self.root).rust, Classification("rust", ("Cargo.toml",)))


class TestCombinedDetection(DetectTestCase):
    def test_go_and_rust(self) -> None:
        write(self.root, "go.mod")
        write(self.root, "go.sum")
        write(self.root, "Cargo.toml")
        write(self.root, "Cargo.lock")
        result = detect(self.root)
        self.assertEqual(result.go, Classification("go", ("go.mod", "go.sum")))
        self.assertEqual(result.rust, Classification("rust", ("Cargo.toml", "Cargo.lock")))

    def test_go_and_rust_alongside_python_and_node(self) -> None:
        write(self.root, "pyproject.toml")
        write(self.root, "package.json", "{}")
        write(self.root, "go.mod")
        write(self.root, "Cargo.toml")
        result = detect(self.root)
        self.assertEqual(result.python, Classification("python", ("pyproject.toml",)))
        self.assertEqual(result.node, Classification("node", ("package.json",)))
        self.assertEqual(result.go, Classification("go", ("go.mod",)))
        self.assertEqual(result.rust, Classification("rust", ("Cargo.toml",)))

    def test_detection_executes_no_commands(self) -> None:
        write(self.root, "go.mod")
        write(self.root, "go.sum")
        write(self.root, "Cargo.toml")
        write(self.root, "Cargo.lock")
        with mock.patch.object(
            subprocess, "Popen", side_effect=AssertionError("command executed")
        ) as popen:
            result = detect(self.root)
        popen.assert_not_called()
        self.assertIsNotNone(result.go)
        self.assertIsNotNone(result.rust)

    def test_repeated_detection_is_identical(self) -> None:
        write(self.root, "go.mod")
        write(self.root, "Cargo.toml")
        write(self.root, "Cargo.lock")
        self.assertEqual(detect(self.root), detect(str(self.root)))


if __name__ == "__main__":
    unittest.main()
