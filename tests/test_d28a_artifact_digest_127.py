import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28a_artifact_digest_127 import (
    ArtifactDigestError,
    DirectoryDigest,
    FileDigest,
    compute_directory_digest,
    render_manifest_json,
    validate_ignore_patterns,
)

HEX_A = "a" * 64
HEX_B = "b" * 64


def write(root: Path, rel: str, data: bytes) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


class TempTreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()


class TestHappyPath(TempTreeTestCase):
    def test_hashes_regular_files_with_sizes_and_sha256(self) -> None:
        write(self.root, "a.txt", b"hello")
        write(self.root, "sub/b.bin", b"\x00\x01")
        digest = compute_directory_digest(self.root)
        self.assertEqual(
            [(f.path, f.size, f.sha256) for f in digest.files],
            [
                ("a.txt", 5, hashlib.sha256(b"hello").hexdigest()),
                ("sub/b.bin", 2, hashlib.sha256(b"\x00\x01").hexdigest()),
            ],
        )
        self.assertEqual(digest.file_count, 2)
        self.assertEqual(digest.total_bytes, 7)

    def test_tree_digest_is_stable_across_calls(self) -> None:
        write(self.root, "x/y.txt", b"same")
        self.assertEqual(
            compute_directory_digest(self.root).tree_sha256,
            compute_directory_digest(str(self.root)).tree_sha256,
        )

    def test_tree_digest_changes_when_content_changes(self) -> None:
        write(self.root, "f.txt", b"one")
        before = compute_directory_digest(self.root).tree_sha256
        write(self.root, "f.txt", b"two")
        self.assertNotEqual(before, compute_directory_digest(self.root).tree_sha256)

    def test_tree_digest_changes_when_path_changes(self) -> None:
        write(self.root, "f.txt", b"data")
        before = compute_directory_digest(self.root).tree_sha256
        os.rename(self.root / "f.txt", self.root / "g.txt")
        self.assertNotEqual(before, compute_directory_digest(self.root).tree_sha256)

    def test_tree_digest_depends_on_file_size_not_only_content_concatenation(self) -> None:
        # "ab" + "c" and "a" + "bc" would concatenate identically; the record format must differ.
        write(self.root, "p1", b"ab")
        write(self.root, "p2", b"c")
        first = compute_directory_digest(self.root).tree_sha256
        for child in list(self.root.iterdir()):
            child.unlink()
        write(self.root, "p1", b"a")
        write(self.root, "p2", b"bc")
        self.assertNotEqual(first, compute_directory_digest(self.root).tree_sha256)

    def test_files_sorted_by_path_regardless_of_creation_order(self) -> None:
        for rel in ["zeta.txt", "alpha/inner.txt", "Beta.txt", "alpha.txt"]:
            write(self.root, rel, rel.encode())
        paths = [f.path for f in compute_directory_digest(self.root).files]
        self.assertEqual(paths, ["Beta.txt", "alpha.txt", "alpha/inner.txt", "zeta.txt"])

    def test_same_content_in_different_creation_order_gives_same_digest(self) -> None:
        other = Path(self._tmp.name) / "other"
        other.mkdir()
        write(self.root, "one.txt", b"1")
        write(self.root, "two.txt", b"2")
        write(other, "two.txt", b"2")
        write(other, "one.txt", b"1")
        self.assertEqual(
            compute_directory_digest(self.root).tree_sha256,
            compute_directory_digest(other).tree_sha256,
        )

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 17)
        write(self.root, "big.bin", data)
        digest = compute_directory_digest(self.root)
        self.assertEqual(digest.files[0].size, len(data))
        self.assertEqual(digest.files[0].sha256, hashlib.sha256(data).hexdigest())

    def test_does_not_modify_tree(self) -> None:
        write(self.root, "keep.txt", b"unchanged")
        compute_directory_digest(self.root, ignore_patterns=["*.tmp"])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["keep.txt"])
        self.assertEqual((self.root / "keep.txt").read_bytes(), b"unchanged")


class TestEdgeCases(TempTreeTestCase):
    def test_empty_directory_has_no_files_and_empty_tree_digest(self) -> None:
        digest = compute_directory_digest(self.root)
        self.assertEqual(digest.files, ())
        self.assertEqual(digest.file_count, 0)
        self.assertEqual(digest.total_bytes, 0)
        self.assertEqual(digest.tree_sha256, hashlib.sha256(b"").hexdigest())

    def test_zero_byte_file_is_hashed(self) -> None:
        write(self.root, "empty.txt", b"")
        digest = compute_directory_digest(self.root)
        self.assertEqual(digest.files[0].size, 0)
        self.assertEqual(digest.files[0].sha256, hashlib.sha256(b"").hexdigest())

    def test_directory_with_only_empty_subdirectories(self) -> None:
        (self.root / "a" / "b").mkdir(parents=True)
        self.assertEqual(compute_directory_digest(self.root).files, ())

    def test_ignore_pattern_matches_basename(self) -> None:
        write(self.root, "keep.txt", b"k")
        write(self.root, "deep/cache.pyc", b"c")
        digest = compute_directory_digest(self.root, ignore_patterns=["*.pyc"])
        self.assertEqual([f.path for f in digest.files], ["keep.txt"])

    def test_ignore_pattern_matches_relative_path(self) -> None:
        write(self.root, "build/out.txt", b"o")
        write(self.root, "src/build.txt", b"s")
        digest = compute_directory_digest(self.root, ignore_patterns=["build/*"])
        self.assertEqual([f.path for f in digest.files], ["src/build.txt"])

    def test_ignored_directory_is_pruned(self) -> None:
        write(self.root, "__pycache__/x.pyc", b"x")
        write(self.root, "pkg/__pycache__/y.pyc", b"y")
        write(self.root, "pkg/mod.py", b"m")
        digest = compute_directory_digest(self.root, ignore_patterns=["__pycache__"])
        self.assertEqual([f.path for f in digest.files], ["pkg/mod.py"])

    def test_ignore_is_case_sensitive(self) -> None:
        write(self.root, "README.MD", b"r")
        digest = compute_directory_digest(self.root, ignore_patterns=["*.md"])
        self.assertEqual([f.path for f in digest.files], ["README.MD"])

    def test_ignoring_everything_gives_empty_digest(self) -> None:
        write(self.root, "a.txt", b"a")
        digest = compute_directory_digest(self.root, ignore_patterns=["*"])
        self.assertEqual(digest.files, ())

    def test_ignored_files_do_not_affect_tree_digest(self) -> None:
        write(self.root, "a.txt", b"a")
        base = compute_directory_digest(self.root).tree_sha256
        write(self.root, "noise.log", b"changing")
        self.assertEqual(compute_directory_digest(self.root, ignore_patterns=["*.log"]).tree_sha256, base)

    def test_ignore_patterns_accept_any_iterable(self) -> None:
        write(self.root, "a.log", b"a")
        digest = compute_directory_digest(self.root, ignore_patterns=("*.log",))
        self.assertEqual(digest.files, ())

    def test_boundary_single_byte_and_long_name(self) -> None:
        name = "n" * 200
        write(self.root, name, b"\xff")
        digest = compute_directory_digest(self.root)
        self.assertEqual(digest.files[0].path, name)
        self.assertEqual(digest.files[0].size, 1)

    def test_unicode_names_are_sorted_by_codepoint(self) -> None:
        write(self.root, "é.txt", b"1")
        write(self.root, "z.txt", b"2")
        paths = [f.path for f in compute_directory_digest(self.root).files]
        self.assertEqual(paths, ["z.txt", "é.txt"])


class TestSymlinkRejection(TempTreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unsupported")

    def test_file_symlink_is_rejected(self) -> None:
        write(self.root, "real.txt", b"r")
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        with self.assertRaisesRegex(ArtifactDigestError, "symbolic links are not allowed: link.txt"):
            compute_directory_digest(self.root)

    def test_directory_symlink_is_rejected(self) -> None:
        write(self.root, "real/x.txt", b"x")
        os.symlink(self.root / "real", self.root / "alias")
        with self.assertRaisesRegex(ArtifactDigestError, "alias"):
            compute_directory_digest(self.root)

    def test_dangling_symlink_is_rejected(self) -> None:
        os.symlink(self.root / "missing", self.root / "dangling")
        with self.assertRaisesRegex(ArtifactDigestError, "dangling"):
            compute_directory_digest(self.root)

    def test_symlink_root_is_rejected(self) -> None:
        real = Path(self._tmp.name) / "real"
        real.mkdir()
        link = Path(self._tmp.name) / "link"
        os.symlink(real, link)
        with self.assertRaisesRegex(ArtifactDigestError, "root must not be a symbolic link"):
            compute_directory_digest(link)

    def test_ignored_symlink_is_still_rejected(self) -> None:
        write(self.root, "real.txt", b"r")
        os.symlink(self.root / "real.txt", self.root / "skip.tmp")
        with self.assertRaisesRegex(ArtifactDigestError, "symbolic links"):
            compute_directory_digest(self.root, ignore_patterns=["*.tmp"])


class TestInvalidInputs(TempTreeTestCase):
    def test_root_must_be_path_like(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "root must be a str or path, got int"):
            compute_directory_digest(42)  # type: ignore[arg-type]

    def test_missing_root(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "root does not exist"):
            compute_directory_digest(self.root / "nope")

    def test_root_is_a_file(self) -> None:
        f = self.root / "file.txt"
        f.write_bytes(b"x")
        with self.assertRaisesRegex(ArtifactDigestError, "root is not a directory"):
            compute_directory_digest(f)

    def test_ignore_patterns_cannot_be_a_bare_string(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "not a single string"):
            compute_directory_digest(self.root, ignore_patterns="*.txt")  # type: ignore[arg-type]

    def test_ignore_pattern_must_be_str(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, r"ignore_patterns\[1\] must be a str, got int"):
            compute_directory_digest(self.root, ignore_patterns=["*.txt", 3])

    def test_ignore_pattern_must_not_be_empty(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, r"ignore_patterns\[0\] must not be empty"):
            compute_directory_digest(self.root, ignore_patterns=[""])

    def test_ignore_pattern_must_not_contain_nul(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "NUL"):
            validate_ignore_patterns(["a\0b"])

    def test_non_string_pattern_iterable_is_validated_directly(self) -> None:
        self.assertEqual(validate_ignore_patterns(["*.a", "b/*"]), ("*.a", "b/*"))
        with self.assertRaises(ArtifactDigestError):
            validate_ignore_patterns([None])

    def test_non_regular_file_is_rejected(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo unsupported")
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(ArtifactDigestError, "unsupported non-regular file: pipe"):
            compute_directory_digest(self.root)


class TestFileDigestValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        item = FileDigest(path="a/b.txt", size=0, sha256=HEX_A)
        self.assertEqual(item.path, "a/b.txt")

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "path must be a str"):
            FileDigest(path=1, size=0, sha256=HEX_A)  # type: ignore[arg-type]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "must not be empty"):
            FileDigest(path="", size=0, sha256=HEX_A)

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "must be relative"):
            FileDigest(path="/etc/x", size=0, sha256=HEX_A)

    def test_rejects_parent_traversal(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "normalised"):
            FileDigest(path="a/../b", size=0, sha256=HEX_A)

    def test_rejects_dot_segment(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "normalised"):
            FileDigest(path="./a", size=0, sha256=HEX_A)

    def test_rejects_backslash_separator(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "'/' separators"):
            FileDigest(path="a\\b", size=0, sha256=HEX_A)

    def test_rejects_nul_in_path(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "NUL"):
            FileDigest(path="a\0b", size=0, sha256=HEX_A)

    def test_rejects_bool_size(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "size must be an int, got bool"):
            FileDigest(path="a", size=True, sha256=HEX_A)  # type: ignore[arg-type]

    def test_rejects_negative_size(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "non-negative"):
            FileDigest(path="a", size=-1, sha256=HEX_A)

    def test_rejects_uppercase_hex(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "64 lowercase hexadecimal"):
            FileDigest(path="a", size=0, sha256="A" * 64)

    def test_rejects_short_hex(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "64 lowercase hexadecimal"):
            FileDigest(path="a", size=0, sha256="abc")

    def test_is_frozen(self) -> None:
        item = FileDigest(path="a", size=0, sha256=HEX_A)
        with self.assertRaises(Exception):
            item.size = 5  # type: ignore[misc]


class TestDirectoryDigestValidation(unittest.TestCase):
    def test_empty_default(self) -> None:
        digest = DirectoryDigest()
        self.assertEqual(digest.files, ())
        self.assertEqual(digest.tree_sha256, hashlib.sha256(b"").hexdigest())

    def test_rejects_non_file_items(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "FileDigest items"):
            DirectoryDigest(files=("a",))  # type: ignore[arg-type]

    def test_rejects_unsorted_files(self) -> None:
        files = (FileDigest("b", 0, HEX_A), FileDigest("a", 0, HEX_A))
        with self.assertRaisesRegex(ArtifactDigestError, "sorted by path"):
            DirectoryDigest(files=files)

    def test_rejects_duplicate_paths(self) -> None:
        files = (FileDigest("a", 0, HEX_A), FileDigest("a", 1, HEX_B))
        with self.assertRaisesRegex(ArtifactDigestError, "duplicate"):
            DirectoryDigest(files=files)

    def test_rejects_mismatched_tree_digest(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "tree_sha256 does not match"):
            DirectoryDigest(files=(FileDigest("a", 0, HEX_A),), tree_sha256=HEX_B)


class TestManifestJson(TempTreeTestCase):
    def test_manifest_contents(self) -> None:
        write(self.root, "b.txt", b"bb")
        write(self.root, "a/c.txt", b"c")
        digest = compute_directory_digest(self.root)
        manifest = json.loads(render_manifest_json(digest))
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["algorithm"], "sha256")
        self.assertEqual(manifest["file_count"], 2)
        self.assertEqual(manifest["total_bytes"], 3)
        self.assertEqual(manifest["tree_sha256"], digest.tree_sha256)
        self.assertEqual(
            [item["path"] for item in manifest["files"]],
            ["a/c.txt", "b.txt"],
        )
        self.assertEqual(manifest["files"][1]["sha256"], hashlib.sha256(b"bb").hexdigest())

    def test_manifest_is_deterministic(self) -> None:
        write(self.root, "x.txt", b"x")
        digest = compute_directory_digest(self.root)
        self.assertEqual(render_manifest_json(digest), render_manifest_json(digest))
        self.assertTrue(render_manifest_json(digest).endswith("\n"))

    def test_empty_manifest(self) -> None:
        manifest = json.loads(render_manifest_json(compute_directory_digest(self.root)))
        self.assertEqual(manifest["files"], [])
        self.assertEqual(manifest["file_count"], 0)

    def test_rejects_non_digest(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "must be a DirectoryDigest, got dict"):
            render_manifest_json({})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
