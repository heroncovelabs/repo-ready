import io
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

from repo_ready.binary_asset_audit import SNIFF_BYTES, audit_binary_assets


class TestBinaryAssetAudit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, data: bytes) -> None:
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)

    def test_empty_tree_is_ok(self) -> None:
        result = audit_binary_assets(self.root)
        self.assertEqual(
            result,
            {
                "root": self.root,
                "max_binary_bytes": 1_048_576,
                "files_scanned": 0,
                "binary": [],
                "archives": [],
                "oversized": [],
                "ok": True,
            },
        )

    def test_text_tree_is_ok(self) -> None:
        self._write("README.md", b"# title\n")
        self._write("src/pkg/mod.py", b"x = 1\n")
        self._write("empty.txt", b"")
        result = audit_binary_assets(self.root)
        self.assertTrue(result["ok"])
        self.assertEqual(result["files_scanned"], 3)

    def test_null_byte_file_flagged_as_binary(self) -> None:
        self._write("bin/tool", b"\x7fELF\x00\x01\x02")
        result = audit_binary_assets(self.root)
        self.assertEqual(result["binary"], ["bin/tool"])
        self.assertFalse(result["ok"])

    def test_null_byte_beyond_sniff_window_not_flagged(self) -> None:
        self._write("late.dat", b"a" * SNIFF_BYTES + b"\x00")
        result = audit_binary_assets(self.root)
        self.assertEqual(result["binary"], [])

    def test_non_utf8_without_null_is_not_binary(self) -> None:
        self._write("latin1.txt", "café\n".encode("latin-1"))
        result = audit_binary_assets(self.root)
        self.assertEqual(result["binary"], [])
        self.assertTrue(result["ok"])

    def test_archive_suffixes_flagged_case_insensitively(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("a.txt", "hello")
        self._write("dist/pkg-1.0-py3-none-any.whl", buf.getvalue())
        self._write("release.TAR", b"plain text pretending to be a tar\n")
        self._write("data.Zip", buf.getvalue())
        self._write("notes.tar.gz.txt", b"not an archive\n")
        result = audit_binary_assets(self.root)
        self.assertEqual(
            result["archives"],
            ["data.Zip", "dist/pkg-1.0-py3-none-any.whl", "release.TAR"],
        )
        self.assertFalse(result["ok"])

    def test_oversized_uses_strict_greater_than(self) -> None:
        self._write("exact.txt", b"a" * 10)
        self._write("big.txt", b"a" * 11)
        result = audit_binary_assets(self.root, max_binary_bytes=10)
        self.assertEqual(result["oversized"], [{"path": "big.txt", "size": 11}])
        self.assertEqual(result["max_binary_bytes"], 10)
        self.assertFalse(result["ok"])

    def test_default_limit_is_one_mebibyte(self) -> None:
        self._write("at_limit.txt", b"a" * 1_048_576)
        self._write("over_limit.txt", b"a" * 1_048_577)
        result = audit_binary_assets(self.root)
        self.assertEqual(
            result["oversized"], [{"path": "over_limit.txt", "size": 1_048_577}]
        )

    def test_zero_limit_flags_every_non_empty_file(self) -> None:
        self._write("empty.txt", b"")
        self._write("one.txt", b"x")
        result = audit_binary_assets(self.root, max_binary_bytes=0)
        self.assertEqual(result["oversized"], [{"path": "one.txt", "size": 1}])

    def test_file_can_hit_multiple_checks(self) -> None:
        self._write("bundle.zip", b"PK\x03\x04" + b"\x00" * 20)
        result = audit_binary_assets(self.root, max_binary_bytes=8)
        self.assertEqual(result["binary"], ["bundle.zip"])
        self.assertEqual(result["archives"], ["bundle.zip"])
        self.assertEqual(result["oversized"], [{"path": "bundle.zip", "size": 24}])

    def test_allowed_directories_are_skipped_at_any_depth(self) -> None:
        self._write("assets/logo.png", b"\x89PNG\x00")
        self._write("static/site.zip", b"PK")
        self._write("tests/fixtures/sample.tar", b"\x00" * 64)
        self._write("pkg/testdata/blob.bin", b"\x00")
        self._write("src/app.py", b"x = 1\n")
        result = audit_binary_assets(self.root, max_binary_bytes=1)
        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual(result["binary"], [])
        self.assertEqual(result["archives"], [])
        self.assertEqual(result["oversized"], [{"path": "src/app.py", "size": 6}])

    def test_allowed_name_as_file_is_still_scanned(self) -> None:
        self._write("assets", b"\x00")
        result = audit_binary_assets(self.root)
        self.assertEqual(result["binary"], ["assets"])

    def test_allowed_directory_match_is_exact(self) -> None:
        self._write("my_assets/logo.png", b"\x00")
        result = audit_binary_assets(self.root)
        self.assertEqual(result["binary"], ["my_assets/logo.png"])

    def test_git_directory_is_skipped(self) -> None:
        self._write(".git/objects/ab/cdef", b"\x00" * 32)
        self._write(".git/packs.zip", b"PK")
        result = audit_binary_assets(self.root)
        self.assertEqual(result["files_scanned"], 0)
        self.assertTrue(result["ok"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_ignored(self) -> None:
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        target = os.path.join(outside.name, "blob.zip")
        with open(target, "wb") as fh:
            fh.write(b"\x00" * 16)
        try:
            os.symlink(target, os.path.join(self.root, "link.zip"))
            os.symlink(outside.name, os.path.join(self.root, "linked_dir"))
        except OSError:
            self.skipTest("cannot create symlinks")
        result = audit_binary_assets(self.root)
        self.assertEqual(result["files_scanned"], 0)
        self.assertTrue(result["ok"])

    def test_results_are_sorted_and_deterministic(self) -> None:
        for rel in ("z/b.bin", "a/c.bin", "m.bin", "a/a.bin"):
            self._write(rel, b"\x00")
        first = audit_binary_assets(self.root)
        second = audit_binary_assets(self.root)
        self.assertEqual(first, second)
        self.assertEqual(first["binary"], ["a/a.bin", "a/c.bin", "m.bin", "z/b.bin"])

    def test_accepts_pathlike_root(self) -> None:
        self._write("a.whl", b"PK")
        result = audit_binary_assets(Path(self.root))
        self.assertEqual(result["root"], self.root)
        self.assertEqual(result["archives"], ["a.whl"])

    def test_invalid_limit_rejected(self) -> None:
        for bad in (-1, 1.5, "10", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    audit_binary_assets(self.root, max_binary_bytes=bad)


if __name__ == "__main__":
    unittest.main()
