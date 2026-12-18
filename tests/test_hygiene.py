import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.hygiene import (
    ENV_FILE,
    LARGE_FILE,
    MISSING_GITIGNORE,
    PRIVATE_KEY,
    scan_repo_hygiene,
)

# Built from parts so no complete key header appears in this source file.
KEY_HEADER = "-----BEGIN " + "RSA PRIVATE" + " KEY-----"
OPENSSH_HEADER = "-----BEGIN " + "OPENSSH PRIVATE" + " KEY-----"
PLAIN_HEADER = "-----BEGIN " + "PRIVATE" + " KEY-----"
SECRET_BODY = "hunter2hunter2hunter2"


class HygieneTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, relpath: str, content: str | bytes = "") -> Path:
        path = self.root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        return path

    def rules(self, **kwargs: int) -> list[tuple[str, str, int | None]]:
        result = scan_repo_hygiene(self.root, **kwargs)
        return [(f["rule"], f["path"], f["line"]) for f in result["findings"]]


class TestCleanRepo(HygieneTestCase):
    def test_clean_repo_passes(self) -> None:
        self.write(".gitignore", ".env\n")
        self.write("src/app.py", "print('hi')\n")
        self.write("README.md", "# Project\n")

        result = scan_repo_hygiene(self.root)

        self.assertEqual(result, {"passed": True, "findings": []})

    def test_accepts_string_root(self) -> None:
        self.write(".gitignore")

        self.assertTrue(scan_repo_hygiene(str(self.root))["passed"])

    def test_env_templates_are_allowed(self) -> None:
        self.write(".gitignore")
        self.write(".env.example", "TOKEN=\n")
        self.write(".env.sample", "TOKEN=\n")
        self.write("config/.env.template", "TOKEN=\n")
        self.write(".envrc", "use flake\n")
        self.write("env.py", "")

        self.assertEqual(self.rules(), [])

    def test_public_key_and_mentions_are_not_flagged(self) -> None:
        self.write(".gitignore")
        self.write("id_rsa.pub", "-----BEGIN " + "PUBLIC KEY-----\n")
        self.write("docs.md", "Never commit a PRIVATE KEY file.\n")

        self.assertEqual(self.rules(), [])


class TestMissingGitignore(HygieneTestCase):
    def test_empty_repo_reports_missing_gitignore(self) -> None:
        result = scan_repo_hygiene(self.root)

        self.assertFalse(result["passed"])
        self.assertEqual(
            result["findings"],
            [
                {
                    "rule": MISSING_GITIGNORE,
                    "path": ".gitignore",
                    "line": None,
                    "message": "repository has no .gitignore",
                }
            ],
        )

    def test_nested_gitignore_does_not_count(self) -> None:
        self.write("sub/.gitignore")

        self.assertEqual(self.rules(), [(MISSING_GITIGNORE, ".gitignore", None)])

    def test_gitignore_directory_does_not_count(self) -> None:
        (self.root / ".gitignore").mkdir()

        self.assertEqual(self.rules(), [(MISSING_GITIGNORE, ".gitignore", None)])


class TestEnvFiles(HygieneTestCase):
    def test_env_files_are_flagged(self) -> None:
        self.write(".gitignore")
        self.write(".env", "TOKEN=hunter2\n")
        self.write("services/api/.env.production", "TOKEN=hunter2\n")
        self.write(".env.local", "TOKEN=hunter2\n")

        self.assertEqual(
            self.rules(),
            [
                (ENV_FILE, ".env", None),
                (ENV_FILE, ".env.local", None),
                (ENV_FILE, "services/api/.env.production", None),
            ],
        )

    def test_env_directory_is_not_a_file_finding(self) -> None:
        self.write(".gitignore")
        self.write(".env/readme.txt", "notes\n")

        self.assertEqual(self.rules(), [])


class TestPrivateKeys(HygieneTestCase):
    def test_reports_each_header_line(self) -> None:
        self.write(".gitignore")
        self.write(
            "keys/server.pem",
            f"comment\n{KEY_HEADER}\n{SECRET_BODY}\n-----END KEY-----\n{PLAIN_HEADER}\n",
        )
        self.write("deploy/id_ed25519", f"{OPENSSH_HEADER}\n{SECRET_BODY}\n")

        self.assertEqual(
            self.rules(),
            [
                (PRIVATE_KEY, "deploy/id_ed25519", 1),
                (PRIVATE_KEY, "keys/server.pem", 2),
                (PRIVATE_KEY, "keys/server.pem", 5),
            ],
        )

    def test_header_inside_binary_content_is_found(self) -> None:
        self.write(".gitignore")
        self.write("blob.bin", b"\x00\xff\xfe\n" + KEY_HEADER.encode() + b"\x00\n")

        self.assertEqual(self.rules(), [(PRIVATE_KEY, "blob.bin", 2)])

    def test_findings_never_include_secret_content(self) -> None:
        self.write(".env", f"TOKEN={SECRET_BODY}\n")
        self.write("key.pem", f"{KEY_HEADER}\n{SECRET_BODY}\n")

        result = scan_repo_hygiene(self.root)

        text = repr(result)
        self.assertNotIn(SECRET_BODY, text)
        self.assertNotIn("BEGIN", text)
        self.assertNotIn(KEY_HEADER, text)


class TestLargeFiles(HygieneTestCase):
    def test_file_over_limit_is_flagged(self) -> None:
        self.write(".gitignore")
        self.write("data.bin", b"x" * 11)
        self.write("exact.bin", b"x" * 10)

        result = scan_repo_hygiene(self.root, max_file_bytes=10)

        self.assertEqual(
            result["findings"],
            [
                {
                    "rule": LARGE_FILE,
                    "path": "data.bin",
                    "line": None,
                    "message": "file is 11 bytes, exceeding the 10 byte limit",
                }
            ],
        )

    def test_default_limit_ignores_small_files(self) -> None:
        self.write(".gitignore")
        self.write("data.bin", b"x" * 1024)

        self.assertEqual(self.rules(), [])

    def test_zero_limit_flags_non_empty_files_only(self) -> None:
        self.write(".gitignore")
        self.write("empty.txt", "")
        self.write("one.txt", "a")

        self.assertEqual(
            self.rules(max_file_bytes=0), [(LARGE_FILE, "one.txt", None)]
        )

    def test_large_file_is_not_scanned_for_keys(self) -> None:
        self.write(".gitignore")
        self.write("big.pem", f"{KEY_HEADER}\n{SECRET_BODY}\n")

        self.assertEqual(
            self.rules(max_file_bytes=5), [(LARGE_FILE, "big.pem", None)]
        )

    def test_invalid_limits_are_rejected(self) -> None:
        for bad in (-1, 1.5, "10", True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    scan_repo_hygiene(self.root, max_file_bytes=bad)  # type: ignore[arg-type]


class TestWalking(HygieneTestCase):
    def test_git_directories_are_skipped(self) -> None:
        self.write(".gitignore")
        self.write(".git/config", f"{KEY_HEADER}\n")
        self.write(".git/.env", "TOKEN=hunter2\n")
        self.write("vendor/lib/.git/objects/blob", b"x" * 100)

        self.assertEqual(self.rules(max_file_bytes=10), [])

    def test_git_file_in_root_is_scanned_like_any_file(self) -> None:
        self.write(".gitignore")
        self.write(".gitmodules", f"{KEY_HEADER}\n")

        self.assertEqual(self.rules(), [(PRIVATE_KEY, ".gitmodules", 1)])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_not_followed(self) -> None:
        self.write(".gitignore")
        with tempfile.TemporaryDirectory() as outside:
            target = Path(outside, "key.pem")
            target.write_text(f"{KEY_HEADER}\n", encoding="utf-8")
            try:
                (self.root / "link.pem").symlink_to(target)
                (self.root / "linked_dir").symlink_to(outside, target_is_directory=True)
            except OSError:
                self.skipTest("cannot create symlinks")

            self.assertEqual(self.rules(), [])

    def test_findings_are_sorted_and_deterministic(self) -> None:
        self.write("z/.env", "A=1\n")
        self.write("a/key.pem", f"x\n{KEY_HEADER}\n")
        self.write("a/.env", "A=1\n")
        self.write("m/big.bin", b"x" * 100)

        first = scan_repo_hygiene(self.root, max_file_bytes=40)
        second = scan_repo_hygiene(self.root, max_file_bytes=40)

        self.assertEqual(first, second)
        self.assertFalse(first["passed"])
        self.assertEqual(
            [(f["rule"], f["path"], f["line"]) for f in first["findings"]],
            [
                (MISSING_GITIGNORE, ".gitignore", None),
                (ENV_FILE, "a/.env", None),
                (PRIVATE_KEY, "a/key.pem", 2),
                (LARGE_FILE, "m/big.bin", None),
                (ENV_FILE, "z/.env", None),
            ],
        )

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            scan_repo_hygiene(self.root / "missing")

    def test_file_root_raises(self) -> None:
        path = self.write("file.txt", "x")

        with self.assertRaises(NotADirectoryError):
            scan_repo_hygiene(path)


if __name__ == "__main__":
    unittest.main()
