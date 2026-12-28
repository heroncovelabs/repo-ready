import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28a_artifact_digest_087 import (
    DigestError,
    FileDigest,
    TreeDigest,
    digest_tree,
    load_manifest,
)

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel_path: str, data: bytes = b"") -> Path:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class DigestTreeTests(TreeTestCase):
    def test_empty_directory(self) -> None:
        result = digest_tree(self.root)
        self.assertEqual(result.files, ())
        self.assertEqual(result.root_digest, EMPTY_SHA256)

    def test_hashes_files_sorted_by_path(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.txt", b"zed")
        self.write("a.txt", b"")
        result = digest_tree(str(self.root))
        self.assertEqual(
            result.files,
            (
                FileDigest("a.txt", 0, EMPTY_SHA256),
                FileDigest("a/z.txt", 3, sha(b"zed")),
                FileDigest("b.txt", 3, sha(b"bee")),
            ),
        )
        lines = "".join(f"{f.sha256}  {f.path}\n" for f in result.files)
        self.assertEqual(result.root_digest, sha(lines.encode()))

    def test_large_file_spanning_chunks(self) -> None:
        data = bytes(range(256)) * 600
        self.write("big.bin", data)
        (entry,) = digest_tree(self.root).files
        self.assertEqual(entry, FileDigest("big.bin", len(data), sha(data)))

    def test_empty_subdirectories_contribute_nothing(self) -> None:
        (self.root / "empty" / "nested").mkdir(parents=True)
        self.assertEqual(digest_tree(self.root).root_digest, EMPTY_SHA256)

    def test_same_content_in_different_trees_is_identical(self) -> None:
        self.write("x/one", b"1")
        self.write("two", b"2")
        with tempfile.TemporaryDirectory() as other:
            other_root = Path(other)
            (other_root / "two").write_bytes(b"2")
            (other_root / "x").mkdir()
            (other_root / "x" / "one").write_bytes(b"1")
            self.assertEqual(digest_tree(self.root), digest_tree(other_root))

    def test_content_or_name_change_alters_root_digest(self) -> None:
        self.write("f", b"a")
        before = digest_tree(self.root).root_digest
        self.write("f", b"b")
        self.assertNotEqual(digest_tree(self.root).root_digest, before)
        (self.root / "f").rename(self.root / "g")
        self.write("g", b"a")
        self.assertNotEqual(digest_tree(self.root).root_digest, before)

    def test_ignore_by_component_name(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/__pycache__/mod.cpython.pyc", b"c")
        self.write("pkg/mod.py", b"m")
        result = digest_tree(self.root, ignore=["*.pyc", "__pycache__"])
        self.assertEqual([f.path for f in result.files], ["keep.py", "pkg/mod.py"])

    def test_ignore_by_relative_path(self) -> None:
        self.write("build/out.log", b"x")
        self.write("src/out.log", b"y")
        result = digest_tree(self.root, ignore=("build/*.log",))
        self.assertEqual([f.path for f in result.files], ["src/out.log"])

    def test_ignore_is_case_sensitive(self) -> None:
        self.write("README.MD", b"r")
        result = digest_tree(self.root, ignore=["*.md"])
        self.assertEqual([f.path for f in result.files], ["README.MD"])

    def test_ignore_everything(self) -> None:
        self.write("a", b"a")
        result = digest_tree(self.root, ignore=["*"])
        self.assertEqual(result, TreeDigest(files=(), root_digest=EMPTY_SHA256))

    def test_does_not_modify_tree(self) -> None:
        self.write("a", b"a")
        before = sorted(p.name for p in self.root.iterdir())
        digest_tree(self.root)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), before)


@unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
class SymlinkTests(TreeTestCase):
    def test_file_symlink_rejected(self) -> None:
        target = self.write("target", b"t")
        (self.root / "link").symlink_to(target)
        with self.assertRaisesRegex(DigestError, "symlinks are not allowed: 'link'"):
            digest_tree(self.root)

    def test_nested_dir_symlink_rejected(self) -> None:
        self.write("real/file", b"f")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "loop").symlink_to(self.root / "real")
        with self.assertRaisesRegex(DigestError, "'sub/loop'"):
            digest_tree(self.root)

    def test_dangling_symlink_rejected(self) -> None:
        (self.root / "dangling").symlink_to(self.root / "missing")
        with self.assertRaises(DigestError):
            digest_tree(self.root)

    def test_ignored_symlink_is_skipped(self) -> None:
        target = self.write("target", b"t")
        (self.root / "link").symlink_to(target)
        result = digest_tree(self.root, ignore=["link"])
        self.assertEqual([f.path for f in result.files], ["target"])

    def test_symlink_root_rejected(self) -> None:
        (self.root / "real").mkdir()
        link = self.root / "link"
        link.symlink_to(self.root / "real", target_is_directory=True)
        with self.assertRaisesRegex(DigestError, "root must not be a symlink"):
            digest_tree(link)


class UnsupportedEntryTests(TreeTestCase):
    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifos unsupported")
    def test_fifo_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(DigestError, "unsupported file type: 'pipe'"):
            digest_tree(self.root)


class ArgumentValidationTests(TreeTestCase):
    def test_root_wrong_type(self) -> None:
        with self.assertRaisesRegex(DigestError, "got int"):
            digest_tree(42)  # type: ignore[arg-type]

    def test_root_empty_string(self) -> None:
        with self.assertRaisesRegex(DigestError, "root must not be empty"):
            digest_tree("")

    def test_root_missing(self) -> None:
        with self.assertRaisesRegex(DigestError, "root does not exist"):
            digest_tree(self.root / "missing")

    def test_root_is_file(self) -> None:
        path = self.write("file", b"x")
        with self.assertRaisesRegex(DigestError, "root is not a directory"):
            digest_tree(path)

    def test_ignore_single_string_rejected(self) -> None:
        with self.assertRaisesRegex(DigestError, "not a single string"):
            digest_tree(self.root, ignore="*.pyc")

    def test_ignore_not_iterable(self) -> None:
        with self.assertRaisesRegex(DigestError, "iterable"):
            digest_tree(self.root, ignore=5)  # type: ignore[arg-type]

    def test_ignore_non_str_pattern(self) -> None:
        with self.assertRaisesRegex(DigestError, r"ignore\[1\] must be a str"):
            digest_tree(self.root, ignore=["ok", None])  # type: ignore[list-item]

    def test_ignore_empty_pattern(self) -> None:
        with self.assertRaisesRegex(DigestError, r"ignore\[0\] must not be empty"):
            digest_tree(self.root, ignore=[""])


class ManifestTests(TreeTestCase):
    def build(self) -> TreeDigest:
        self.write("b", b"bee")
        self.write("a/c", b"sea")
        return digest_tree(self.root)

    def test_json_is_stable_and_sorted(self) -> None:
        result = self.build()
        text = result.to_json()
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(text, digest_tree(self.root).to_json())
        data = json.loads(text)
        self.assertEqual(list(data), ["algorithm", "files", "root_digest", "version"])
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["algorithm"], "sha256")
        self.assertEqual([r["path"] for r in data["files"]], ["a/c", "b"])
        self.assertEqual(data["files"][1], {"path": "b", "sha256": sha(b"bee"), "size": 3})

    def test_round_trip(self) -> None:
        result = self.build()
        self.assertEqual(load_manifest(result.to_json()), result)

    def test_round_trip_empty(self) -> None:
        result = digest_tree(self.root)
        self.assertEqual(load_manifest(result.to_json()), result)

    def test_unsorted_records_are_sorted(self) -> None:
        manifest = self.build().to_manifest()
        manifest["files"].reverse()
        loaded = load_manifest(json.dumps(manifest))
        self.assertEqual([f.path for f in loaded.files], ["a/c", "b"])


class LoadManifestErrorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = {"path": "a", "size": 1, "sha256": sha(b"a")}

    def manifest(self, **overrides: object) -> str:
        files = overrides.pop("files", [self.record])
        data: dict[str, object] = {
            "version": 1,
            "algorithm": "sha256",
            "root_digest": "0" * 64,
            "files": files,
        }
        data.update(overrides)
        return json.dumps(data)

    def assertRejected(self, text: str, message: str) -> None:
        with self.assertRaisesRegex(DigestError, message):
            load_manifest(text)

    def test_non_str_input(self) -> None:
        self.assertRejected(b"{}", "must be a str")  # type: ignore[arg-type]

    def test_invalid_json(self) -> None:
        self.assertRejected("{not json", "not valid JSON")

    def test_empty_text(self) -> None:
        self.assertRejected("", "not valid JSON")

    def test_not_object(self) -> None:
        self.assertRejected("[]", "must be a JSON object")

    def test_missing_and_unknown_keys(self) -> None:
        self.assertRejected('{"version": 1}', "missing keys: algorithm, files, root_digest")
        self.assertRejected(self.manifest(extra=True), "unknown keys: extra")

    def test_bad_version(self) -> None:
        self.assertRejected(self.manifest(version=2), "unsupported manifest version: 2")
        self.assertRejected(self.manifest(version=True), "unsupported manifest version")
        self.assertRejected(self.manifest(version="1"), "unsupported manifest version")

    def test_bad_algorithm(self) -> None:
        self.assertRejected(self.manifest(algorithm="md5"), "unsupported algorithm: 'md5'")

    def test_bad_root_digest(self) -> None:
        self.assertRejected(self.manifest(root_digest="A" * 64), "root_digest must be 64")
        self.assertRejected(self.manifest(root_digest="0" * 63), "root_digest must be 64")

    def test_files_not_list(self) -> None:
        self.assertRejected(self.manifest(files={}), "'files' must be a list")

    def test_record_not_object(self) -> None:
        self.assertRejected(self.manifest(files=["a"]), r"files\[0\] must be an object")

    def test_record_keys(self) -> None:
        self.assertRejected(self.manifest(files=[{"path": "a"}]), r"files\[0\] is missing keys")
        extra = dict(self.record, mode=420)
        self.assertRejected(self.manifest(files=[extra]), r"files\[0\] has unknown keys: mode")

    def test_record_bad_path(self) -> None:
        for path in ("", 7, "/abs", "a//b", "./a", "a/../b", "dir/"):
            with self.subTest(path=path):
                record = dict(self.record, path=path)
                self.assertRejected(self.manifest(files=[record]), r"files\[0\]\.path")

    def test_record_bad_size(self) -> None:
        for size in (-1, 1.0, True, "1", None):
            with self.subTest(size=size):
                record = dict(self.record, size=size)
                self.assertRejected(self.manifest(files=[record]), r"files\[0\]\.size")

    def test_record_bad_sha256(self) -> None:
        record = dict(self.record, sha256="xyz")
        self.assertRejected(self.manifest(files=[record]), r"files\[0\]\.sha256")

    def test_duplicate_paths(self) -> None:
        self.assertRejected(
            self.manifest(files=[self.record, self.record]), "duplicate path in manifest: 'a'"
        )

    def test_root_digest_mismatch(self) -> None:
        self.assertRejected(self.manifest(), "root_digest does not match")

    def test_boundary_size_zero_accepted(self) -> None:
        record = {"path": "empty", "size": 0, "sha256": EMPTY_SHA256}
        root = sha(f"{EMPTY_SHA256}  empty\n".encode())
        loaded = load_manifest(self.manifest(files=[record], root_digest=root))
        self.assertEqual(loaded.files, (FileDigest("empty", 0, EMPTY_SHA256),))


if __name__ == "__main__":
    unittest.main()
