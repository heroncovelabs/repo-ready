import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28a_artifact_digest_037 import (
    DigestError,
    FileDigest,
    TreeDigest,
    digest_tree,
    manifest_to_json,
    parse_manifest,
)

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


class DigestTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "tree"
        self.root.mkdir()

    def write(self, rel: str, data: bytes = b"") -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class DigestTreeTests(DigestTestCase):
    def test_empty_directory(self) -> None:
        result = digest_tree(self.root)
        self.assertEqual(result, TreeDigest(root_sha256=EMPTY_SHA256, files=()))

    def test_hashes_files_with_sorted_posix_paths(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.bin", b"\x00\x01")
        self.write("a-b", b"")
        result = digest_tree(str(self.root))
        self.assertEqual(
            result.files,
            (
                FileDigest("a-b", 0, EMPTY_SHA256),
                FileDigest("a/z.bin", 2, hashlib.sha256(b"\x00\x01").hexdigest()),
                FileDigest("b.txt", 3, hashlib.sha256(b"bee").hexdigest()),
            ),
        )

    def test_large_file_spanning_chunks(self) -> None:
        data = b"x" * ((1 << 16) * 2 + 1)
        self.write("big", data)
        (item,) = digest_tree(self.root).files
        self.assertEqual(item.size, len(data))
        self.assertEqual(item.sha256, hashlib.sha256(data).hexdigest())

    def test_deterministic_across_creation_order(self) -> None:
        self.write("one/x", b"1")
        self.write("two", b"2")
        first = digest_tree(self.root)
        other = Path(self.root.parent) / "other"
        other.mkdir()
        (other / "two").write_bytes(b"2")
        (other / "one").mkdir()
        (other / "one" / "x").write_bytes(b"1")
        self.assertEqual(digest_tree(other), first)

    def test_root_digest_changes_with_content_and_path(self) -> None:
        self.write("f", b"a")
        base = digest_tree(self.root).root_sha256
        self.write("f", b"b")
        changed_content = digest_tree(self.root).root_sha256
        os.rename(self.root / "f", self.root / "g")
        changed_path = digest_tree(self.root).root_sha256
        self.assertEqual(len({base, changed_content, changed_path}), 3)

    def test_empty_subdirectories_are_not_listed(self) -> None:
        (self.root / "empty").mkdir()
        self.assertEqual(digest_tree(self.root).files, ())

    def test_ignore_component_pattern_at_any_depth(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/deep.pyc", b"d")
        self.write(".git/config", b"c")
        result = digest_tree(self.root, ignore=["*.pyc", ".git"])
        self.assertEqual([item.path for item in result.files], ["keep.py"])

    def test_ignore_path_pattern_matches_full_relative_path(self) -> None:
        self.write("build/out", b"o")
        self.write("src/build/keep", b"k")
        result = digest_tree(self.root, ignore=("build/",))
        self.assertEqual([item.path for item in result.files], ["src/build/keep"])
        result = digest_tree(self.root, ignore=("src/*/keep",))
        self.assertEqual([item.path for item in result.files], ["build/out"])

    def test_ignore_is_case_sensitive(self) -> None:
        self.write("README", b"r")
        result = digest_tree(self.root, ignore=["readme"])
        self.assertEqual([item.path for item in result.files], ["README"])

    def test_ignore_accepts_generator(self) -> None:
        self.write("a.log", b"")
        self.write("b", b"")
        result = digest_tree(self.root, ignore=(p for p in ["*.log"]))
        self.assertEqual([item.path for item in result.files], ["b"])

    def test_ignored_directory_is_not_descended(self) -> None:
        self.write("vendor/real", b"")
        os.symlink(self.root / "vendor" / "real", self.root / "vendor" / "link")
        self.assertEqual(digest_tree(self.root, ignore=["vendor"]).files, ())

    def test_unicode_file_names(self) -> None:
        self.write("café.txt", b"c")
        (item,) = digest_tree(self.root).files
        self.assertEqual(item.path, "café.txt")


class DigestTreeErrorTests(DigestTestCase):
    def test_rejects_file_symlink(self) -> None:
        target = self.write("target", b"t")
        os.symlink(target, self.root / "link")
        with self.assertRaisesRegex(DigestError, "symlinks are not supported: link"):
            digest_tree(self.root)

    def test_rejects_directory_symlink(self) -> None:
        (self.root / "dir").mkdir()
        os.symlink(self.root / "dir", self.root / "sub", target_is_directory=True)
        with self.assertRaisesRegex(DigestError, "symlinks are not supported: sub"):
            digest_tree(self.root)

    def test_rejects_dangling_symlink(self) -> None:
        os.symlink(self.root / "missing", self.root / "dangling")
        with self.assertRaisesRegex(DigestError, "symlinks are not supported"):
            digest_tree(self.root)

    def test_rejects_symlink_root(self) -> None:
        link = self.root.parent / "link"
        os.symlink(self.root, link, target_is_directory=True)
        with self.assertRaisesRegex(DigestError, "root must not be a symlink"):
            digest_tree(link)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires mkfifo")
    def test_rejects_special_files(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(DigestError, "unsupported file type: pipe"):
            digest_tree(self.root)

    def test_rejects_missing_root(self) -> None:
        with self.assertRaisesRegex(DigestError, "root is not a directory"):
            digest_tree(self.root / "missing")

    def test_rejects_file_root(self) -> None:
        path = self.write("file", b"")
        with self.assertRaisesRegex(DigestError, "root is not a directory"):
            digest_tree(path)

    def test_rejects_invalid_root_types(self) -> None:
        with self.assertRaisesRegex(DigestError, "root must be a str or path, got int"):
            digest_tree(3)  # type: ignore[arg-type]
        with self.assertRaisesRegex(DigestError, "root must not be empty"):
            digest_tree("")

    def test_rejects_invalid_ignore_arguments(self) -> None:
        cases = [
            ("*.pyc", "not a single string"),
            (5, "ignore must be iterable, got int"),
            ([1], "ignore pattern must be a str, got int"),
            ([""], "must not be empty"),
            (["  "], "must not be empty"),
            (["a\0b"], "must not contain NUL"),
            (["/abs"], "must be relative"),
        ]
        for ignore, message in cases:
            with self.subTest(ignore=ignore):
                with self.assertRaisesRegex(DigestError, message):
                    digest_tree(self.root, ignore=ignore)  # type: ignore[arg-type]


class ManifestTests(DigestTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("b", b"bee")
        self.write("a/c", b"sea")
        self.digest = digest_tree(self.root)

    def manifest(self) -> dict:
        return json.loads(manifest_to_json(self.digest))

    def test_manifest_layout_is_stable(self) -> None:
        text = manifest_to_json(self.digest)
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(text, manifest_to_json(digest_tree(self.root)))
        data = json.loads(text)
        self.assertEqual(list(data), ["algorithm", "files", "root_sha256", "version"])
        self.assertEqual(data["algorithm"], "sha256")
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["root_sha256"], self.digest.root_sha256)
        self.assertEqual(
            data["files"][0],
            {"path": "a/c", "sha256": hashlib.sha256(b"sea").hexdigest(), "size": 3},
        )

    def test_round_trip(self) -> None:
        self.assertEqual(parse_manifest(manifest_to_json(self.digest)), self.digest)

    def test_round_trip_empty(self) -> None:
        empty = TreeDigest(root_sha256=EMPTY_SHA256, files=())
        self.assertEqual(parse_manifest(manifest_to_json(empty)), empty)

    def test_manifest_to_json_rejects_wrong_type(self) -> None:
        with self.assertRaisesRegex(DigestError, "digest must be a TreeDigest, got dict"):
            manifest_to_json({})  # type: ignore[arg-type]

    def test_parse_rejects_non_string_and_bad_json(self) -> None:
        with self.assertRaisesRegex(DigestError, "manifest must be a str, got bytes"):
            parse_manifest(b"{}")  # type: ignore[arg-type]
        with self.assertRaisesRegex(DigestError, "not valid JSON"):
            parse_manifest("{")
        with self.assertRaisesRegex(DigestError, "must be a JSON object"):
            parse_manifest("[]")

    def test_parse_rejects_malformed_top_level(self) -> None:
        mutations = [
            (lambda d: d.pop("files"), "manifest keys must be exactly"),
            (lambda d: d.update(extra=1), "manifest keys must be exactly"),
            (lambda d: d.update(version=2), "unsupported manifest version"),
            (lambda d: d.update(version=True), "unsupported manifest version"),
            (lambda d: d.update(version=1.0), "unsupported manifest version"),
            (lambda d: d.update(algorithm="md5"), "unsupported algorithm"),
            (lambda d: d.update(files={}), "'files' must be a list"),
            (lambda d: d.update(root_sha256="0" * 64), "root_sha256 does not match"),
            (lambda d: d.update(root_sha256=None), "root_sha256 does not match"),
            (lambda d: d["files"].reverse(), "unique and sorted"),
            (lambda d: d["files"].append(d["files"][-1]), "unique and sorted"),
        ]
        for mutate, message in mutations:
            with self.subTest(message=message):
                data = self.manifest()
                mutate(data)
                with self.assertRaisesRegex(DigestError, message):
                    parse_manifest(json.dumps(data))

    def test_parse_rejects_malformed_records(self) -> None:
        good = {"path": "x", "size": 0, "sha256": EMPTY_SHA256}
        records = [
            ("nope", r"files\[0\] must be a JSON object"),
            ({"path": "x"}, r"files\[0\] keys must be exactly"),
            ({**good, "mode": 1}, r"files\[0\] keys must be exactly"),
            ({**good, "path": ""}, r"files\[0\]\.path must be a non-empty string"),
            ({**good, "path": 7}, r"files\[0\]\.path must be a non-empty string"),
            ({**good, "path": "/abs"}, "not a normalized relative path"),
            ({**good, "path": "a/../b"}, "not a normalized relative path"),
            ({**good, "path": "a//b"}, "not a normalized relative path"),
            ({**good, "path": "./a"}, "not a normalized relative path"),
            ({**good, "size": -1}, r"files\[0\]\.size must be a non-negative integer"),
            ({**good, "size": True}, r"files\[0\]\.size must be a non-negative integer"),
            ({**good, "size": 1.5}, r"files\[0\]\.size must be a non-negative integer"),
            ({**good, "sha256": "A" * 64}, r"files\[0\]\.sha256 must be 64 lowercase hex"),
            ({**good, "sha256": "a" * 63}, r"files\[0\]\.sha256 must be 64 lowercase hex"),
        ]
        for record, message in records:
            with self.subTest(record=record):
                text = json.dumps(
                    {"version": 1, "algorithm": "sha256", "root_sha256": "", "files": [record]}
                )
                with self.assertRaisesRegex(DigestError, message):
                    parse_manifest(text)


if __name__ == "__main__":
    unittest.main()
