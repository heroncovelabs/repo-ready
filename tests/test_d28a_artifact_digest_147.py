import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready.d28a_artifact_digest_147 import (
    DigestError,
    FileDigest,
    TreeDigest,
    compute_root_digest,
    digest_tree,
    parse_manifest,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"") -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class TestDigestTree(TreeTestCase):
    def test_hashes_files_sorted_by_path(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.txt", b"zed")
        self.write("a/c.txt", b"")
        tree = digest_tree(self.root)
        self.assertEqual(
            tree.files,
            (
                FileDigest("a/c.txt", 0, EMPTY_SHA),
                FileDigest("a/z.txt", 3, sha(b"zed")),
                FileDigest("b.txt", 3, sha(b"bee")),
            ),
        )
        self.assertEqual(tree.total_size, 6)
        self.assertEqual(tree.root_digest, compute_root_digest(tree.files))

    def test_empty_directory(self) -> None:
        (self.root / "empty").mkdir()
        tree = digest_tree(self.root)
        self.assertEqual(tree.files, ())
        self.assertEqual(tree.total_size, 0)
        self.assertEqual(tree.root_digest, sha(b"[]"))

    def test_independent_of_location_and_creation_order(self) -> None:
        self.write("x/1", b"one")
        self.write("y", b"two")
        with tempfile.TemporaryDirectory() as other:
            other_root = Path(other)
            (other_root / "y").write_bytes(b"two")
            (other_root / "x").mkdir()
            (other_root / "x" / "1").write_bytes(b"one")
            os.utime(other_root / "y", (0, 0))
            self.assertEqual(digest_tree(self.root), digest_tree(other_root))

    def test_content_change_alters_root_digest(self) -> None:
        path = self.write("f", b"v1")
        before = digest_tree(self.root).root_digest
        path.write_bytes(b"v2")
        self.assertNotEqual(before, digest_tree(self.root).root_digest)

    def test_rename_alters_root_digest(self) -> None:
        path = self.write("f", b"same")
        before = digest_tree(self.root).root_digest
        path.rename(self.root / "g")
        self.assertNotEqual(before, digest_tree(self.root).root_digest)

    def test_large_file_spans_chunks(self) -> None:
        data = bytes(range(256)) * 1024
        self.write("big.bin", data)
        (record,) = digest_tree(self.root).files
        self.assertEqual((record.size, record.sha256), (len(data), sha(data)))

    def test_accepts_str_root(self) -> None:
        self.write("f", b"x")
        self.assertEqual(digest_tree(str(self.root)), digest_tree(self.root))

    def test_results_are_frozen(self) -> None:
        tree = digest_tree(self.root)
        with self.assertRaises(FrozenInstanceError):
            tree.root_digest = "x"  # type: ignore[misc]


class TestIgnorePatterns(TreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/mod.py", b"m")
        self.write("pkg/__pycache__/mod.pyc", b"c")
        self.write("node_modules/dep/index.js", b"j")
        self.write("docs/notes.md", b"n")

    def paths(self, *patterns: str) -> list[str]:
        return [f.path for f in digest_tree(self.root, patterns).files]

    def test_basename_glob(self) -> None:
        self.assertEqual(
            self.paths("*.pyc"),
            ["docs/notes.md", "keep.py", "node_modules/dep/index.js", "pkg/mod.py"],
        )

    def test_ignored_directory_is_pruned(self) -> None:
        self.assertEqual(
            self.paths("node_modules", "__pycache__"),
            ["docs/notes.md", "drop.pyc", "keep.py", "pkg/mod.py"],
        )

    def test_relative_path_pattern(self) -> None:
        self.assertEqual(
            self.paths("docs/*", "pkg/__pycache__", "node_modules"),
            ["drop.pyc", "keep.py", "pkg/mod.py"],
        )

    def test_matching_is_case_sensitive(self) -> None:
        self.assertIn("keep.py", self.paths("KEEP.PY"))

    def test_ignore_everything(self) -> None:
        tree = digest_tree(self.root, ["*"])
        self.assertEqual(tree.files, ())

    def test_ignore_accepts_any_iterable(self) -> None:
        self.assertEqual(
            digest_tree(self.root, iter(["*.pyc"])), digest_tree(self.root, ("*.pyc",))
        )

    def test_invalid_patterns(self) -> None:
        cases = {
            "*.pyc": "not a single string",
            42: "iterable of patterns",
            (1,): "must be a str",
            ("",): "must not be empty",
            ("   ",): "must not be empty",
            ("a\x00b",): "NUL",
            ("/abs",): "must be relative",
        }
        for ignore, message in cases.items():
            with self.subTest(ignore=ignore):
                with self.assertRaisesRegex(DigestError, message):
                    digest_tree(self.root, ignore)  # type: ignore[arg-type]


@unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
class TestRejectedEntries(TreeTestCase):
    def test_file_symlink_rejected(self) -> None:
        target = self.write("real.txt", b"r")
        os.symlink(target, self.root / "link.txt")
        with self.assertRaisesRegex(DigestError, "symlinks are not allowed: link.txt"):
            digest_tree(self.root)

    def test_nested_directory_symlink_rejected(self) -> None:
        self.write("sub/real.txt", b"r")
        os.symlink(self.root / "sub", self.root / "sub" / "loop")
        with self.assertRaisesRegex(DigestError, "symlinks are not allowed: sub/loop"):
            digest_tree(self.root)

    def test_dangling_symlink_rejected(self) -> None:
        os.symlink(self.root / "missing", self.root / "dangling")
        with self.assertRaisesRegex(DigestError, "dangling"):
            digest_tree(self.root)

    def test_ignored_symlink_is_skipped(self) -> None:
        target = self.write("real.txt", b"r")
        os.symlink(target, self.root / "link.txt")
        tree = digest_tree(self.root, ["link.txt"])
        self.assertEqual([f.path for f in tree.files], ["real.txt"])

    def test_symlink_root_rejected(self) -> None:
        link = self.root / "rootlink"
        (self.root / "dir").mkdir()
        os.symlink(self.root / "dir", link)
        with self.assertRaisesRegex(DigestError, "root is a symlink"):
            digest_tree(link)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifos unsupported")
    def test_fifo_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(DigestError, "unsupported file type: pipe"):
            digest_tree(self.root)


class TestRootValidation(TreeTestCase):
    def test_missing_root(self) -> None:
        with self.assertRaisesRegex(DigestError, "does not exist"):
            digest_tree(self.root / "nope")

    def test_root_is_file(self) -> None:
        path = self.write("file.txt")
        with self.assertRaisesRegex(DigestError, "not a directory"):
            digest_tree(path)

    def test_empty_root(self) -> None:
        with self.assertRaisesRegex(DigestError, "must not be empty"):
            digest_tree("")

    def test_wrong_root_types(self) -> None:
        for root in (None, 3, b"/tmp"):
            with self.subTest(root=root):
                with self.assertRaisesRegex(DigestError, "root must be a str or path"):
                    digest_tree(root)  # type: ignore[arg-type]


class TestManifest(TreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("b", b"bee")
        self.write("a/c", b"see")
        self.tree = digest_tree(self.root)

    def manifest(self) -> dict:
        return json.loads(self.tree.to_json())

    def test_manifest_shape(self) -> None:
        self.assertEqual(
            self.tree.to_manifest(),
            {
                "version": 1,
                "algorithm": "sha256",
                "root_digest": self.tree.root_digest,
                "file_count": 2,
                "total_size": 6,
                "files": [
                    {"path": "a/c", "size": 3, "sha256": sha(b"see")},
                    {"path": "b", "size": 3, "sha256": sha(b"bee")},
                ],
            },
        )

    def test_json_is_canonical(self) -> None:
        text = self.tree.to_json()
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(text, digest_tree(self.root).to_json())
        self.assertEqual(text, json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n")
        compact = self.tree.to_json(indent=None)
        self.assertNotIn("\n", compact.rstrip("\n"))

    def test_invalid_indent(self) -> None:
        for indent in (-1, True, "2"):
            with self.subTest(indent=indent):
                with self.assertRaisesRegex(DigestError, "indent"):
                    self.tree.to_json(indent=indent)  # type: ignore[arg-type]

    def test_round_trip(self) -> None:
        self.assertEqual(parse_manifest(self.tree.to_json()), self.tree)
        self.assertEqual(parse_manifest(self.tree.to_json(indent=None)), self.tree)

    def test_round_trip_empty_tree(self) -> None:
        empty = TreeDigest(root_digest=compute_root_digest([]), files=())
        self.assertEqual(parse_manifest(empty.to_json()), empty)

    def test_root_digest_is_order_independent(self) -> None:
        self.assertEqual(
            compute_root_digest(reversed(self.tree.files)), self.tree.root_digest
        )

    def test_malformed_documents(self) -> None:
        for text, message in (
            ("not json", "not valid JSON"),
            ("[]", "must be a JSON object"),
            ("{}", "manifest keys"),
        ):
            with self.subTest(text=text):
                with self.assertRaisesRegex(DigestError, message):
                    parse_manifest(text)
        with self.assertRaisesRegex(DigestError, "must be a str"):
            parse_manifest(b"{}")  # type: ignore[arg-type]

    def test_malformed_top_level_fields(self) -> None:
        cases = [
            ("version", 2, "unsupported manifest version"),
            ("version", True, "unsupported manifest version"),
            ("algorithm", "md5", "unsupported algorithm"),
            ("files", {}, "'files' must be a list"),
            ("file_count", 3, "file_count"),
            ("total_size", 7, "total_size"),
            ("root_digest", "0" * 64, "root_digest does not match"),
        ]
        for key, value, message in cases:
            with self.subTest(key=key, value=value):
                data = self.manifest()
                data[key] = value
                with self.assertRaisesRegex(DigestError, message):
                    parse_manifest(json.dumps(data))

    def test_extra_key_rejected(self) -> None:
        data = self.manifest()
        data["extra"] = 1
        with self.assertRaisesRegex(DigestError, "manifest keys"):
            parse_manifest(json.dumps(data))

    def test_malformed_records(self) -> None:
        good = {"path": "a", "size": 1, "sha256": "a" * 64}
        cases = [
            ("not a record", "must be an object"),
            ({"path": "a", "size": 1}, "must be an object"),
            ({**good, "extra": 1}, "must be an object"),
            ({**good, "path": ""}, "non-empty string"),
            ({**good, "path": 5}, "non-empty string"),
            ({**good, "path": "/abs"}, "normalized relative path"),
            ({**good, "path": "a/../b"}, "normalized relative path"),
            ({**good, "path": "a//b"}, "normalized relative path"),
            ({**good, "path": "./a"}, "normalized relative path"),
            ({**good, "size": -1}, "non-negative integer"),
            ({**good, "size": 1.5}, "non-negative integer"),
            ({**good, "size": True}, "non-negative integer"),
            ({**good, "sha256": "A" * 64}, "64 lowercase hex"),
            ({**good, "sha256": "a" * 63}, "64 lowercase hex"),
            ({**good, "sha256": None}, "64 lowercase hex"),
        ]
        for record, message in cases:
            with self.subTest(record=record):
                data = self.manifest()
                data["files"] = [record]
                with self.assertRaisesRegex(DigestError, f"file record 0: .*{message}"):
                    parse_manifest(json.dumps(data))

    def test_unsorted_or_duplicate_records(self) -> None:
        for files in (
            list(reversed(self.manifest()["files"])),
            self.manifest()["files"][:1] * 2,
        ):
            with self.subTest(files=files):
                data = self.manifest()
                data["files"] = files
                with self.assertRaisesRegex(DigestError, "sorted by path"):
                    parse_manifest(json.dumps(data))


if __name__ == "__main__":
    unittest.main()
