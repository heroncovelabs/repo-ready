import dataclasses
import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.hermetic import HermeticFinding, lint_hermeticity


class HermeticTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "repo"
        self.root.mkdir()
        self.outside = Path(tmp.name).resolve() / "outside"
        self.outside.mkdir()

    def write(self, rel: str, text: str) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    def keys(self, **kwargs) -> list[tuple[str, str, str, int]]:
        return [
            (f.rule_id, f.severity, f.relpath, f.line)
            for f in lint_hermeticity(self.root, **kwargs)
        ]


class TestFinding(HermeticTestCase):
    def test_finding_is_frozen(self) -> None:
        finding = HermeticFinding("HERM002", "warn", "a", 0, "m")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.line = 1  # type: ignore[misc]

    def test_clean_repository_has_no_findings(self) -> None:
        self.write("README.md", "hello\n")
        self.assertEqual(lint_hermeticity(self.root), [])


class TestUnpinnedFrom(HermeticTestCase):
    def test_unpinned_and_latest_images(self) -> None:
        self.write(
            "Dockerfile",
            """\
            FROM python:3.12-slim
            FROM ubuntu
            FROM --platform=linux/amd64 node:latest AS web
            """,
        )
        self.write("docker/Dockerfile.dev", "from alpine:3.19\n")
        self.assertEqual(
            self.keys(),
            [
                ("HERM001", "warn", "Dockerfile", 1),
                ("HERM001", "error", "Dockerfile", 2),
                ("HERM001", "error", "Dockerfile", 3),
                ("HERM001", "warn", "docker/Dockerfile.dev", 1),
            ],
        )

    def test_pinned_digest_scratch_and_stage_are_clean(self) -> None:
        digest = "sha256:" + "a" * 64
        self.write(
            "Dockerfile",
            f"""\
            FROM python:3.12-slim@{digest} AS build
            FROM registry.example.com:5000/app@{digest}
            FROM build
            FROM scratch
            """,
        )
        self.assertEqual(self.keys(), [])

    def test_non_dockerfile_is_ignored(self) -> None:
        self.write("notes.txt", "FROM ubuntu:latest\n")
        self.assertEqual(self.keys(), [])


class TestOversizedBlob(HermeticTestCase):
    def test_file_over_limit_is_reported(self) -> None:
        self.write("data/big.bin", "x" * 11)
        self.write("data/exact.bin", "x" * 10)
        self.assertEqual(self.keys(max_blob_bytes=10), [("HERM002", "warn", "data/big.bin", 0)])

    def test_skipped_directories_are_not_walked(self) -> None:
        for rel in (".git/big", ".venv/big", "node_modules/pkg/big"):
            self.write(rel, "x" * 100)
        self.assertEqual(self.keys(max_blob_bytes=10), [])


class TestEscapingSymlink(HermeticTestCase):
    def test_symlinks_outside_root_are_errors(self) -> None:
        secret = self.outside / "secret.txt"
        secret.write_text("x" * 100, encoding="utf-8")
        (self.outside / "Dockerfile").write_text("FROM ubuntu\n", encoding="utf-8")
        os.symlink(secret, self.root / "leak.txt")
        os.symlink(self.outside, self.root / "linked_dir")
        self.assertEqual(
            self.keys(max_blob_bytes=10),
            [
                ("HERM003", "error", "leak.txt", 0),
                ("HERM003", "error", "linked_dir", 0),
            ],
        )

    def test_symlinks_inside_root_are_clean(self) -> None:
        self.write("src/a.txt", "a\n")
        os.symlink("src/a.txt", self.root / "a_link")
        os.symlink("src", self.root / "src_link")
        self.assertEqual(self.keys(), [])


class TestExternalUrlInTests(HermeticTestCase):
    def test_external_urls_in_network_calls(self) -> None:
        self.write(
            "tests/unit/test_net.py",
            """\
            import httpx
            import requests
            import urllib.request as ur
            from urllib.request import urlopen

            def test_x():
                requests.get("https://api.github.com/repos")
                httpx.post(url="http://pypi.org/simple")
                ur.urlopen("https://example.org")
                urlopen("http://10.0.0.1:8000/")
            """,
        )
        self.assertEqual(
            self.keys(),
            [
                ("HERM004", "warn", "tests/unit/test_net.py", 7),
                ("HERM004", "warn", "tests/unit/test_net.py", 8),
                ("HERM004", "warn", "tests/unit/test_net.py", 9),
                ("HERM004", "warn", "tests/unit/test_net.py", 10),
            ],
        )

    def test_local_and_example_urls_are_exempt(self) -> None:
        self.write(
            "tests/test_local.py",
            """\
            import requests

            def test_x():
                requests.get("http://localhost:8080/health")
                requests.get("http://127.0.0.1/")
                requests.get("https://example.com/path")
                requests.get("https://api.example.com/path")
            """,
        )
        self.assertEqual(self.keys(), [])

    def test_urls_outside_network_calls_or_tests_are_ignored(self) -> None:
        self.write(
            "tests/test_docs.py",
            """\
            DOCS = "https://docs.python.org"

            def test_x():
                print("https://github.com")
            """,
        )
        self.write(
            "src/client.py",
            """\
            import requests
            requests.get("https://api.github.com")
            """,
        )
        self.assertEqual(self.keys(), [])


class TestOrdering(HermeticTestCase):
    def test_sorted_and_deduplicated(self) -> None:
        self.write("Dockerfile", "FROM ubuntu\n")
        self.write(
            "tests/test_net.py",
            """\
            import requests
            requests.get("https://a.test/x", params="https://a.test/x")
            """,
        )
        self.write("a_big.bin", "x" * 1000)
        findings = lint_hermeticity(self.root, max_blob_bytes=500)
        self.assertEqual(
            [(f.relpath, f.line, f.rule_id) for f in findings],
            [
                ("Dockerfile", 1, "HERM001"),
                ("a_big.bin", 0, "HERM002"),
                ("tests/test_net.py", 2, "HERM004"),
            ],
        )
        self.assertEqual(findings, lint_hermeticity(self.root, max_blob_bytes=500))


if __name__ == "__main__":
    unittest.main()
