import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28a_artifact_digest_057 import (
    ALGORITHM,
    MANIFEST_VERSION,
    DigestError,
    FileDigest,
    TreeDigest,
    hash_tree,
    manifest_json,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(root: Path, rel: str, data: bytes = b"") -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


class _TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()


class TestHashTreeHappyPath(_TempTreeCase):
    def test_single_file(self) -> None:
        _write(self.root, "a.txt", b"hello")
        tree = hash_tree(self.root)
        self.assertEqual(tree.files, (FileDigest("a.txt", 5, _sha(b"hello")),))
        self.assertIsInstance(tree, TreeDigest)

    def test_nested_files_use_posix_relative_paths(self) -> None:
        _write(self.root, "pkg/sub/mod.py", b"x = 1\n")
        tree = hash_tree(self.root)
        self.assertEqual([f.path for f in tree.files], ["pkg/sub/mod.py"])

    def test_accepts_str_root(self) -> None:
        _write(self.root, "a.txt", b"a")
        self.assertEqual(hash_tree(str(self.root)), hash_tree(self.root))

    def test_same_content_same_digest(self) -> None:
        other = Path(self._tmp.name) / "other"
        other.mkdir()
        _write(self.root, "a.txt", b"data")
        _write(other, "a.txt", b"data")
        self.assertEqual(hash_tree(self.root), hash_tree(other))

    def test_edit_changes_tree_digest(self) -> None:
        _write(self.root, "a.txt", b"one")
        before = hash_tree(self.root).tree_sha256
        _write(self.root, "a.txt", b"two")
        self.assertNotEqual(before, hash_tree(self.root).tree_sha256)

    def test_rename_changes_tree_digest(self) -> None:
        _write(self.root, "a.txt", b"same")
        before = hash_tree(self.root).tree_sha256
        (self.root / "a.txt").rename(self.root / "b.txt")
        self.assertNotEqual(before, hash_tree(self.root).tree_sha256)

    def test_files_sorted_by_path_regardless_of_creation_order(self) -> None:
        for rel in ["z.txt", "a/b.txt", "a-b/c.txt", "m.txt", "a/a.txt"]:
            _write(self.root, rel, rel.encode())
        paths = [f.path for f in hash_tree(self.root).files]
        self.assertEqual(paths, sorted(paths))
        self.assertEqual(paths, ["a-b/c.txt", "a/a.txt", "a/b.txt", "m.txt", "z.txt"])

    def test_deterministic_across_repeated_calls(self) -> None:
        for i in range(5):
            _write(self.root, f"d{i}/f.bin", bytes([i]) * (i + 1))
        self.assertEqual(hash_tree(self.root), hash_tree(self.root))

    def test_large_file_is_streamed_correctly(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        _write(self.root, "big.bin", data)
        tree = hash_tree(self.root)
        self.assertEqual(tree.files[0].size, len(data))
        self.assertEqual(tree.files[0].sha256, _sha(data))


class TestHashTreeEdgeCases(_TempTreeCase):
    def test_empty_directory_has_no_files(self) -> None:
        tree = hash_tree(self.root)
        self.assertEqual(tree.files, ())
        self.assertEqual(tree.tree_sha256, _sha(b"[]"))

    def test_empty_directories_are_not_listed(self) -> None:
        (self.root / "empty" / "nested").mkdir(parents=True)
        self.assertEqual(hash_tree(self.root).files, ())

    def test_zero_byte_file(self) -> None:
        _write(self.root, "empty.txt", b"")
        tree = hash_tree(self.root)
        self.assertEqual(tree.files, (FileDigest("empty.txt", 0, _sha(b"")),))

    def test_dotfiles_are_hashed(self) -> None:
        _write(self.root, ".hidden", b"h")
        self.assertEqual([f.path for f in hash_tree(self.root).files], [".hidden"])

    def test_non_ascii_name_is_allowed(self) -> None:
        _write(self.root, "café.txt", b"c")
        self.assertEqual([f.path for f in hash_tree(self.root).files], ["café.txt"])

    def test_ignore_empty_iterable_is_noop(self) -> None:
        _write(self.root, "a.txt", b"a")
        self.assertEqual(hash_tree(self.root, ignore=[]), hash_tree(self.root))

    def test_duplicate_patterns_are_harmless(self) -> None:
        _write(self.root, "a.pyc", b"a")
        _write(self.root, "b.txt", b"b")
        tree = hash_tree(self.root, ignore=["*.pyc", "*.pyc"])
        self.assertEqual([f.path for f in tree.files], ["b.txt"])


class TestIgnorePatterns(_TempTreeCase):
    def test_basename_pattern_matches_at_any_depth(self) -> None:
        _write(self.root, "a.pyc", b"1")
        _write(self.root, "pkg/b.pyc", b"2")
        _write(self.root, "pkg/c.py", b"3")
        tree = hash_tree(self.root, ignore=["*.pyc"])
        self.assertEqual([f.path for f in tree.files], ["pkg/c.py"])

    def test_directory_name_prunes_whole_subtree(self) -> None:
        _write(self.root, "__pycache__/x.pyc", b"1")
        _write(self.root, "pkg/__pycache__/y.pyc", b"2")
        _write(self.root, "pkg/keep.py", b"3")
        tree = hash_tree(self.root, ignore=["__pycache__"])
        self.assertEqual([f.path for f in tree.files], ["pkg/keep.py"])

    def test_relative_path_pattern(self) -> None:
        _write(self.root, "docs/readme.md", b"d")
        _write(self.root, "other/readme.md", b"o")
        tree = hash_tree(self.root, ignore=["docs/*"])
        self.assertEqual([f.path for f in tree.files], ["other/readme.md"])

    def test_ignored_directory_contents_are_not_hashed(self) -> None:
        _write(self.root, "skip/secret.txt", b"s")
        _write(self.root, "keep.txt", b"k")
        tree = hash_tree(self.root, ignore=["skip"])
        self.assertEqual([f.path for f in tree.files], ["keep.txt"])

    def test_ignoring_everything_yields_empty_tree(self) -> None:
        _write(self.root, "a.txt", b"a")
        tree = hash_tree(self.root, ignore=["*"])
        self.assertEqual(tree.files, ())
        self.assertEqual(tree.tree_sha256, _sha(b"[]"))

    def test_ignore_accepts_generator(self) -> None:
        _write(self.root, "a.pyc", b"a")
        _write(self.root, "b.txt", b"b")
        tree = hash_tree(self.root, ignore=(p for p in ["*.pyc"]))
        self.assertEqual([f.path for f in tree.files], ["b.txt"])

    def test_ignore_as_tuple(self) -> None:
        _write(self.root, "a.pyc", b"a")
        _write(self.root, "b.txt", b"b")
        tree = hash_tree(self.root, ignore=("*.pyc",))
        self.assertEqual([f.path for f in tree.files], ["b.txt"])

    def test_ignore_is_case_sensitive(self) -> None:
        _write(self.root, "A.PYC", b"a")
        tree = hash_tree(self.root, ignore=["*.pyc"])
        self.assertEqual([f.path for f in tree.files], ["A.PYC"])


class TestSymlinkRejection(_TempTreeCase):
    def _symlink(self, target: str, link: Path) -> None:
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError) as exc:  # pragma: no cover
            self.skipTest(f"symlinks unavailable: {exc}")

    def test_symlinked_file_is_rejected(self) -> None:
        _write(self.root, "real.txt", b"r")
        self._symlink("real.txt", self.root / "link.txt")
        with self.assertRaisesRegex(DigestError, "symlinks are not allowed"):
            hash_tree(self.root)

    def test_symlinked_directory_is_rejected(self) -> None:
        _write(self.root, "real/f.txt", b"r")
        self._symlink("real", self.root / "alias")
        with self.assertRaisesRegex(DigestError, "symlinks are not allowed"):
            hash_tree(self.root)

    def test_dangling_symlink_is_rejected(self) -> None:
        self._symlink("missing", self.root / "dangling")
        with self.assertRaisesRegex(DigestError, "symlinks are not allowed"):
            hash_tree(self.root)

    def test_symlink_root_is_rejected(self) -> None:
        _write(self.root, "a.txt", b"a")
        link = Path(self._tmp.name) / "linkroot"
        self._symlink(str(self.root), link)
        with self.assertRaisesRegex(DigestError, "root"):
            hash_tree(link)

    def test_ignored_symlink_is_skipped(self) -> None:
        _write(self.root, "a.txt", b"a")
        self._symlink("a.txt", self.root / "skip.lnk")
        tree = hash_tree(self.root, ignore=["*.lnk"])
        self.assertEqual([f.path for f in tree.files], ["a.txt"])


class TestInvalidInput(_TempTreeCase):
    def test_root_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            hash_tree(None)  # type: ignore[arg-type]

    def test_root_bytes_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            hash_tree(b"/tmp")  # type: ignore[arg-type]

    def test_root_int_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            hash_tree(3)  # type: ignore[arg-type]

    def test_empty_root_is_error(self) -> None:
        with self.assertRaisesRegex(DigestError, "non-empty"):
            hash_tree("")

    def test_missing_root_is_error(self) -> None:
        missing = self.root / "nope"
        with self.assertRaisesRegex(DigestError, "does not exist"):
            hash_tree(missing)

    def test_file_root_is_error(self) -> None:
        _write(self.root, "f.txt", b"f")
        with self.assertRaisesRegex(DigestError, "not a directory"):
            hash_tree(self.root / "f.txt")

    def test_ignore_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            hash_tree(self.root, ignore="*.pyc")  # type: ignore[arg-type]

    def test_ignore_non_iterable_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            hash_tree(self.root, ignore=3)  # type: ignore[arg-type]

    def test_ignore_non_str_entry_is_type_error(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be str"):
            hash_tree(self.root, ignore=["*.pyc", 1])  # type: ignore[list-item]

    def test_ignore_empty_pattern_is_error(self) -> None:
        with self.assertRaisesRegex(DigestError, "must not be empty"):
            hash_tree(self.root, ignore=[""])

    def test_ignore_whitespace_pattern_is_error(self) -> None:
        with self.assertRaisesRegex(DigestError, "must not be empty"):
            hash_tree(self.root, ignore=["   "])

    def test_digest_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DigestError, ValueError))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "mkfifo unavailable")
    def test_fifo_is_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(DigestError, "unsupported file type"):
            hash_tree(self.root)

    @unittest.skipIf(os.name == "nt" or os.geteuid() == 0, "permissions not enforced")
    def test_unreadable_file_is_error(self) -> None:
        _write(self.root, "locked.txt", b"x")
        (self.root / "locked.txt").chmod(0)
        self.addCleanup(lambda: (self.root / "locked.txt").chmod(0o644))
        with self.assertRaisesRegex(DigestError, "cannot read file"):
            hash_tree(self.root)

    @unittest.skipIf(os.name == "nt" or os.geteuid() == 0, "permissions not enforced")
    def test_unlistable_directory_is_error(self) -> None:
        (self.root / "sealed").mkdir()
        (self.root / "sealed").chmod(0)
        self.addCleanup(lambda: (self.root / "sealed").chmod(0o755))
        with self.assertRaisesRegex(DigestError, "cannot list directory"):
            hash_tree(self.root)


class TestManifestJson(_TempTreeCase):
    def test_manifest_structure(self) -> None:
        _write(self.root, "a.txt", b"abc")
        text = manifest_json(hash_tree(self.root))
        doc = json.loads(text)
        self.assertEqual(doc["algorithm"], ALGORITHM)
        self.assertEqual(doc["version"], MANIFEST_VERSION)
        self.assertEqual(
            doc["files"],
            [{"path": "a.txt", "sha256": _sha(b"abc"), "size": 3}],
        )
        self.assertEqual(doc["tree_sha256"], hash_tree(self.root).tree_sha256)

    def test_manifest_ends_with_newline_and_is_sorted_keys(self) -> None:
        text = manifest_json(hash_tree(self.root))
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(
            json.loads(text),
            {
                "algorithm": "sha256",
                "files": [],
                "tree_sha256": _sha(b"[]"),
                "version": 1,
            },
        )
        self.assertLess(text.index('"algorithm"'), text.index('"version"'))

    def test_manifest_is_deterministic(self) -> None:
        for rel in ["b.txt", "a/c.txt", "a/b.txt"]:
            _write(self.root, rel, rel.encode())
        self.assertEqual(
            manifest_json(hash_tree(self.root)),
            manifest_json(hash_tree(self.root)),
        )

    def test_manifest_rejects_non_tree(self) -> None:
        with self.assertRaises(TypeError):
            manifest_json({"files": []})  # type: ignore[arg-type]

    def test_manifest_of_manually_built_tree(self) -> None:
        tree = TreeDigest(files=(FileDigest("x", 1, "ab"),), tree_sha256="cd")
        doc = json.loads(manifest_json(tree))
        self.assertEqual(doc["files"], [{"path": "x", "sha256": "ab", "size": 1}])
        self.assertEqual(doc["tree_sha256"], "cd")

    def test_manifest_writes_nothing_to_disk(self) -> None:
        _write(self.root, "a.txt", b"a")
        before = sorted(p.name for p in Path(self._tmp.name).rglob("*"))
        manifest_json(hash_tree(self.root))
        after = sorted(p.name for p in Path(self._tmp.name).rglob("*"))
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
