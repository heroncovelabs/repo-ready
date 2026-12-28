import hashlib
import json
import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28a_artifact_digest_097 import (
    MANIFEST_VERSION,
    DigestError,
    DirectoryDigest,
    FileDigest,
    digest_tree,
    parse_manifest,
    to_manifest,
)

H = "0" * 64


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _TempTree(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.mkdtemp(prefix="d28a097-")
        self.root = Path(self._tmp) / "tree"
        self.root.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def write(self, rel: str, data: bytes = b"x") -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


class TestFileDigest(unittest.TestCase):
    def test_valid_record(self) -> None:
        f = FileDigest(path="a/b.txt", sha256=H, size=0)
        self.assertEqual(f.path, "a/b.txt")

    def test_rejects_unclean_paths(self) -> None:
        for bad in ("", "/abs", "../x", "a/../b", "a//b", "./a", "a/", "a\\b", "a\x00b", 5):
            with self.subTest(path=bad):
                with self.assertRaises(DigestError):
                    FileDigest(path=bad, sha256=H, size=1)  # type: ignore[arg-type]

    def test_rejects_bad_sha(self) -> None:
        for bad in ("", "G" * 64, "A" * 64, "0" * 63, "0" * 65, 1):
            with self.subTest(sha=bad):
                with self.assertRaises(DigestError):
                    FileDigest(path="a", sha256=bad, size=1)  # type: ignore[arg-type]

    def test_rejects_bad_size(self) -> None:
        for bad in (-1, True, 1.0, "1", None):
            with self.subTest(size=bad):
                with self.assertRaises(DigestError):
                    FileDigest(path="a", sha256=H, size=bad)  # type: ignore[arg-type]

    def test_size_boundary_zero_accepted(self) -> None:
        self.assertEqual(FileDigest(path="a", sha256=H, size=0).size, 0)


class TestDirectoryDigestValidation(unittest.TestCase):
    def test_empty_tuple_ok_with_empty_hash(self) -> None:
        d = DirectoryDigest(files=(), tree_sha256=hashlib.sha256(b"").hexdigest())
        self.assertEqual(d.files, ())

    def test_rejects_list_files(self) -> None:
        with self.assertRaises(DigestError):
            DirectoryDigest(files=[], tree_sha256=hashlib.sha256(b"").hexdigest())  # type: ignore[arg-type]

    def test_rejects_unsorted_files(self) -> None:
        files = (FileDigest("b", H, 1), FileDigest("a", H, 1))
        with self.assertRaises(DigestError):
            DirectoryDigest(files=files, tree_sha256=H)

    def test_rejects_duplicate_paths(self) -> None:
        files = (FileDigest("a", H, 1), FileDigest("a", H, 1))
        with self.assertRaises(DigestError):
            DirectoryDigest(files=files, tree_sha256=H)

    def test_rejects_tree_hash_mismatch(self) -> None:
        with self.assertRaises(DigestError):
            DirectoryDigest(files=(FileDigest("a", H, 1),), tree_sha256="1" * 64)


class TestDigestTree(_TempTree):
    def test_empty_directory(self) -> None:
        d = digest_tree(self.root)
        self.assertEqual(d.files, ())
        self.assertEqual(d.tree_sha256, _sha(b""))

    def test_single_file_digest_and_size(self) -> None:
        self.write("f.txt", b"hello")
        d = digest_tree(self.root)
        self.assertEqual(d.files, (FileDigest("f.txt", _sha(b"hello"), 5),))

    def test_zero_byte_file(self) -> None:
        self.write("empty", b"")
        d = digest_tree(self.root)
        self.assertEqual(d.files, (FileDigest("empty", _sha(b""), 0),))

    def test_nested_paths_use_posix_separators(self) -> None:
        self.write("a/b/c.txt", b"c")
        d = digest_tree(self.root)
        self.assertEqual([f.path for f in d.files], ["a/b/c.txt"])

    def test_large_file_crosses_chunk_boundary(self) -> None:
        data = os.urandom(3 * (1 << 16) + 17)
        self.write("big.bin", data)
        d = digest_tree(self.root)
        self.assertEqual(d.files[0].size, len(data))
        self.assertEqual(d.files[0].sha256, _sha(data))

    def test_deterministic_regardless_of_creation_order(self) -> None:
        self.write("z.txt", b"1")
        self.write("a.txt", b"2")
        self.write("m/k.txt", b"3")
        first = digest_tree(self.root)
        other = Path(self._tmp) / "other"
        other.mkdir()
        for rel, data in (("m/k.txt", b"3"), ("a.txt", b"2"), ("z.txt", b"1")):
            p = other / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        self.assertEqual(first, digest_tree(other))
        self.assertEqual([f.path for f in first.files], ["a.txt", "m/k.txt", "z.txt"])

    def test_ordering_is_codepoint_not_directory_walk(self) -> None:
        # "a-b" < "a/b" in byte order ('-' 0x2d < '/' 0x2f): files sorted by full path.
        self.write("a/b", b"1")
        self.write("a-b", b"2")
        d = digest_tree(self.root)
        self.assertEqual([f.path for f in d.files], ["a-b", "a/b"])

    def test_content_change_changes_tree_hash(self) -> None:
        self.write("f", b"one")
        before = digest_tree(self.root).tree_sha256
        self.write("f", b"two")
        self.assertNotEqual(before, digest_tree(self.root).tree_sha256)

    def test_rename_changes_tree_hash(self) -> None:
        self.write("f", b"same")
        before = digest_tree(self.root).tree_sha256
        os.rename(self.root / "f", self.root / "g")
        self.assertNotEqual(before, digest_tree(self.root).tree_sha256)

    def test_root_as_pathlike_and_str_agree(self) -> None:
        self.write("f", b"x")
        self.assertEqual(digest_tree(self.root), digest_tree(str(self.root)))

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestError):
            digest_tree(self.root / "nope")

    def test_root_that_is_file_rejected(self) -> None:
        self.write("f", b"x")
        with self.assertRaisesRegex(DigestError, "not a directory"):
            digest_tree(self.root / "f")

    def test_empty_root_string_rejected(self) -> None:
        with self.assertRaises(DigestError):
            digest_tree("")

    def test_non_path_root_rejected(self) -> None:
        for bad in (None, 3, b"bytes-not-allowed"):
            with self.subTest(root=bad):
                with self.assertRaises(DigestError):
                    digest_tree(bad)  # type: ignore[arg-type]


class TestIgnorePatterns(_TempTree):
    def test_basename_glob_ignores_files_anywhere(self) -> None:
        self.write("keep.txt", b"k")
        self.write("sub/skip.pyc", b"s")
        self.write("sub/deep/also.pyc", b"s")
        d = digest_tree(self.root, ["*.pyc"])
        self.assertEqual([f.path for f in d.files], ["keep.txt"])

    def test_directory_pattern_prunes_whole_subtree(self) -> None:
        self.write("build/out/a.bin", b"a")
        self.write("src/main.py", b"m")
        d = digest_tree(self.root, ["build"])
        self.assertEqual([f.path for f in d.files], ["src/main.py"])

    def test_full_relative_path_pattern(self) -> None:
        self.write("docs/a.md", b"a")
        self.write("other/docs/a.md", b"b")
        d = digest_tree(self.root, ["docs/*.md"])
        self.assertEqual([f.path for f in d.files], ["other/docs/a.md"])

    def test_matching_is_case_sensitive(self) -> None:
        self.write("README.md", b"r")
        d = digest_tree(self.root, ["readme.md"])
        self.assertEqual([f.path for f in d.files], ["README.md"])

    def test_ignoring_everything_yields_empty_digest(self) -> None:
        self.write("a", b"a")
        d = digest_tree(self.root, ["*"])
        self.assertEqual(d.files, ())
        self.assertEqual(d.tree_sha256, _sha(b""))

    def test_ignored_entries_do_not_affect_hash(self) -> None:
        self.write("a", b"a")
        base = digest_tree(self.root, ["*.log"])
        self.write("noise.log", b"changes")
        self.assertEqual(digest_tree(self.root, ["*.log"]), base)

    def test_ignored_symlink_is_not_inspected(self) -> None:
        self.write("a", b"a")
        os.symlink("/nonexistent-target", self.root / "link.log")
        d = digest_tree(self.root, ["*.log"])
        self.assertEqual([f.path for f in d.files], ["a"])

    def test_none_and_empty_pattern_list_equivalent(self) -> None:
        self.write("a", b"a")
        self.assertEqual(digest_tree(self.root, None), digest_tree(self.root, []))

    def test_rejects_bare_string_patterns(self) -> None:
        with self.assertRaises(DigestError):
            digest_tree(self.root, "*.pyc")  # type: ignore[arg-type]

    def test_rejects_non_string_or_blank_patterns(self) -> None:
        for bad in ([1], [""], ["   "], [None]):
            with self.subTest(patterns=bad):
                with self.assertRaises(DigestError):
                    digest_tree(self.root, bad)  # type: ignore[arg-type]


class TestSymlinkAndSpecialFiles(_TempTree):
    def test_symlink_to_file_rejected(self) -> None:
        self.write("real", b"r")
        os.symlink(self.root / "real", self.root / "link")
        with self.assertRaisesRegex(DigestError, "symlink 'link'"):
            digest_tree(self.root)

    def test_symlink_to_directory_rejected_not_followed(self) -> None:
        self.write("dir/x", b"x")
        os.symlink(self.root / "dir", self.root / "dlink")
        with self.assertRaisesRegex(DigestError, "dlink"):
            digest_tree(self.root)

    def test_dangling_symlink_rejected(self) -> None:
        os.symlink("missing-target", self.root / "dangling")
        with self.assertRaises(DigestError):
            digest_tree(self.root)

    def test_symlink_root_rejected(self) -> None:
        real = Path(self._tmp) / "real"
        real.mkdir()
        link = Path(self._tmp) / "rootlink"
        os.symlink(real, link)
        with self.assertRaisesRegex(DigestError, "symlink"):
            digest_tree(link)

    def test_fifo_rejected(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo unavailable")
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(DigestError, "special file 'pipe'"):
            digest_tree(self.root)


class TestManifest(_TempTree):
    def test_round_trip(self) -> None:
        self.write("b.txt", b"bb")
        self.write("a/c.txt", b"c")
        d = digest_tree(self.root)
        text = to_manifest(d)
        self.assertEqual(parse_manifest(text), d)

    def test_output_is_deterministic_and_newline_terminated(self) -> None:
        self.write("f", b"x")
        d = digest_tree(self.root)
        self.assertEqual(to_manifest(d), to_manifest(d))
        self.assertTrue(to_manifest(d).endswith("\n"))

    def test_manifest_structure(self) -> None:
        self.write("f", b"abc")
        doc = json.loads(to_manifest(digest_tree(self.root)))
        self.assertEqual(doc["version"], MANIFEST_VERSION)
        self.assertEqual(doc["files"], [{"path": "f", "sha256": _sha(b"abc"), "size": 3}])
        self.assertEqual(set(doc), {"version", "tree_sha256", "files"})

    def test_empty_manifest_round_trip(self) -> None:
        d = digest_tree(self.root)
        self.assertEqual(parse_manifest(to_manifest(d)), d)

    def test_to_manifest_rejects_non_digest(self) -> None:
        with self.assertRaises(DigestError):
            to_manifest({"files": []})  # type: ignore[arg-type]

    def _doc(self, **overrides: object) -> str:
        base: dict[str, object] = {"version": MANIFEST_VERSION, "tree_sha256": _sha(b""), "files": []}
        base.update(overrides)
        return json.dumps(base)

    def test_parse_rejects_invalid_json(self) -> None:
        with self.assertRaisesRegex(DigestError, "not valid JSON"):
            parse_manifest("{nope")

    def test_parse_rejects_non_object(self) -> None:
        with self.assertRaises(DigestError):
            parse_manifest("[]")

    def test_parse_rejects_missing_or_extra_top_keys(self) -> None:
        with self.assertRaises(DigestError):
            parse_manifest(json.dumps({"version": 1, "files": []}))
        with self.assertRaises(DigestError):
            parse_manifest(json.dumps({"version": 1, "tree_sha256": _sha(b""), "files": [], "x": 1}))

    def test_parse_rejects_wrong_version(self) -> None:
        for bad in (0, 2, "1", True):
            with self.subTest(version=bad):
                with self.assertRaises(DigestError):
                    parse_manifest(self._doc(version=bad))

    def test_parse_rejects_non_list_files(self) -> None:
        with self.assertRaises(DigestError):
            parse_manifest(self._doc(files={}))

    def test_parse_rejects_malformed_records(self) -> None:
        bad_records = [
            "not-an-object",
            {"path": "a", "sha256": H},
            {"path": "a", "sha256": H, "size": 1, "extra": 2},
            {"path": 1, "sha256": H, "size": 1},
            {"path": "a", "sha256": "xyz", "size": 1},
            {"path": "a", "sha256": H, "size": -1},
            {"path": "a", "sha256": H, "size": "1"},
            {"path": "../escape", "sha256": H, "size": 1},
        ]
        for rec in bad_records:
            with self.subTest(record=rec):
                with self.assertRaises(DigestError):
                    parse_manifest(self._doc(files=[rec]))

    def test_parse_rejects_unsorted_or_duplicate_records(self) -> None:
        r1 = {"path": "b", "sha256": H, "size": 1}
        r2 = {"path": "a", "sha256": H, "size": 1}
        with self.assertRaises(DigestError):
            parse_manifest(self._doc(files=[r1, r2]))
        with self.assertRaises(DigestError):
            parse_manifest(self._doc(files=[r2, r2]))

    def test_parse_rejects_tampered_tree_hash(self) -> None:
        self.write("f", b"x")
        doc = json.loads(to_manifest(digest_tree(self.root)))
        doc["tree_sha256"] = "1" * 64
        with self.assertRaises(DigestError):
            parse_manifest(json.dumps(doc))

    def test_parse_rejects_non_string(self) -> None:
        with self.assertRaises(DigestError):
            parse_manifest(b"{}")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
