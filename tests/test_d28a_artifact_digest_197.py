import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28a_artifact_digest_197 import (
    DigestError,
    FileDigest,
    TreeDigest,
    digest_tree,
    manifest_json,
    parse_manifest,
)

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, relative: str, data: bytes = b"") -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class DigestTreeTests(TreeTestCase):
    def test_empty_directory(self) -> None:
        tree = digest_tree(self.root)
        self.assertEqual(tree.files, ())
        self.assertEqual(tree.total_size, 0)
        self.assertEqual(tree.algorithm, "sha256")
        self.assertEqual(tree.digest, hashlib.sha256(b"[]").hexdigest())

    def test_files_are_hashed_and_sorted(self) -> None:
        self.write("b.txt", b"bravo")
        self.write("a/z.txt", b"zulu")
        self.write("a/empty.bin")
        tree = digest_tree(str(self.root))
        self.assertEqual(
            tree.files,
            (
                FileDigest("a/empty.bin", 0, EMPTY_SHA256),
                FileDigest("a/z.txt", 4, hashlib.sha256(b"zulu").hexdigest()),
                FileDigest("b.txt", 5, hashlib.sha256(b"bravo").hexdigest()),
            ),
        )
        self.assertEqual(tree.total_size, 9)

    def test_large_file_spanning_chunks(self) -> None:
        data = bytes(range(256)) * 1024
        self.write("big.bin", data)
        (entry,) = digest_tree(self.root).files
        self.assertEqual(entry.size, len(data))
        self.assertEqual(entry.sha256, hashlib.sha256(data).hexdigest())

    def test_digest_is_independent_of_metadata(self) -> None:
        path = self.write("a.txt", b"same")
        before = digest_tree(self.root)
        os.utime(path, (0, 0))
        path.chmod(0o600)
        self.assertEqual(digest_tree(self.root), before)

    def test_digest_changes_with_content_and_name(self) -> None:
        path = self.write("a.txt", b"one")
        original = digest_tree(self.root).digest
        path.write_bytes(b"two")
        self.assertNotEqual(digest_tree(self.root).digest, original)
        path.write_bytes(b"one")
        path.rename(self.root / "b.txt")
        self.assertNotEqual(digest_tree(self.root).digest, original)

    def test_identical_trees_in_different_roots_match(self) -> None:
        self.write("x/one.txt", b"1")
        self.write("two.txt", b"2")
        with tempfile.TemporaryDirectory() as other:
            other_root = Path(other)
            (other_root / "two.txt").write_bytes(b"2")
            (other_root / "x").mkdir()
            (other_root / "x" / "one.txt").write_bytes(b"1")
            self.assertEqual(digest_tree(other_root), digest_tree(self.root))

    def test_empty_subdirectories_are_not_recorded(self) -> None:
        (self.root / "empty" / "nested").mkdir(parents=True)
        self.assertEqual(digest_tree(self.root), digest_tree(self.root, ignore=["empty"]))
        self.assertEqual(digest_tree(self.root).files, ())

    def test_does_not_modify_tree(self) -> None:
        self.write("a.txt", b"keep")
        before = sorted(p.relative_to(self.root) for p in self.root.rglob("*"))
        digest_tree(self.root)
        after = sorted(p.relative_to(self.root) for p in self.root.rglob("*"))
        self.assertEqual(after, before)


class IgnorePatternTests(TreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("src/main.py", b"main")
        self.write("src/main.pyc", b"bytecode")
        self.write("build/out.bin", b"out")
        self.write("docs/build/page.html", b"page")
        self.write("README", b"readme")

    def paths(self, *patterns: str) -> list[str]:
        return [entry.path for entry in digest_tree(self.root, ignore=patterns).files]

    def test_component_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(self.paths("build"), ["README", "src/main.py", "src/main.pyc"])

    def test_glob_on_file_names(self) -> None:
        self.assertNotIn("src/main.pyc", self.paths("*.pyc"))
        self.assertIn("src/main.py", self.paths("*.pyc"))

    def test_full_relative_path_pattern(self) -> None:
        self.assertEqual(
            self.paths("docs/build/*"),
            ["README", "build/out.bin", "src/main.py", "src/main.pyc"],
        )

    def test_patterns_are_case_sensitive(self) -> None:
        self.assertIn("README", self.paths("readme"))

    def test_ignore_accepts_any_iterable(self) -> None:
        tree = digest_tree(self.root, ignore=(p for p in ["build", "*.pyc"]))
        self.assertEqual([e.path for e in tree.files], ["README", "src/main.py"])

    def test_ignoring_everything(self) -> None:
        self.assertEqual(self.paths("*"), [])

    def test_ignored_symlink_is_skipped(self) -> None:
        (self.root / "link").symlink_to(self.root / "README")
        self.assertNotIn("link", self.paths("link"))


class RejectionTests(TreeTestCase):
    def test_symlink_to_file_rejected(self) -> None:
        self.write("real.txt", b"x")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "link.txt").symlink_to(self.root / "real.txt")
        with self.assertRaisesRegex(DigestError, r"symbolic links are not allowed: 'sub/link.txt'"):
            digest_tree(self.root)

    def test_symlink_to_directory_rejected(self) -> None:
        (self.root / "real").mkdir()
        (self.root / "dirlink").symlink_to(self.root / "real", target_is_directory=True)
        with self.assertRaisesRegex(DigestError, "symbolic links"):
            digest_tree(self.root)

    def test_dangling_symlink_rejected(self) -> None:
        (self.root / "dangling").symlink_to(self.root / "missing")
        with self.assertRaisesRegex(DigestError, "symbolic links"):
            digest_tree(self.root)

    def test_root_symlink_rejected(self) -> None:
        (self.root / "real").mkdir()
        link = self.root / "rootlink"
        link.symlink_to(self.root / "real", target_is_directory=True)
        with self.assertRaisesRegex(DigestError, "root must not be a symbolic link"):
            digest_tree(link)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires mkfifo")
    def test_special_file_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(DigestError, "unsupported file type: 'pipe'"):
            digest_tree(self.root)

    def test_missing_root(self) -> None:
        with self.assertRaisesRegex(DigestError, "root is not a directory"):
            digest_tree(self.root / "missing")

    def test_root_is_a_file(self) -> None:
        path = self.write("file.txt", b"x")
        with self.assertRaisesRegex(DigestError, "root is not a directory"):
            digest_tree(path)

    def test_single_string_ignore_rejected(self) -> None:
        with self.assertRaisesRegex(DigestError, "not a single string"):
            digest_tree(self.root, ignore="*.pyc")

    def test_non_iterable_ignore_rejected(self) -> None:
        with self.assertRaisesRegex(DigestError, "ignore must be iterable, got int"):
            digest_tree(self.root, ignore=5)  # type: ignore[arg-type]

    def test_non_string_pattern_rejected(self) -> None:
        with self.assertRaisesRegex(DigestError, "ignore pattern must be str, got bytes"):
            digest_tree(self.root, ignore=[b"*.pyc"])  # type: ignore[list-item]

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaisesRegex(DigestError, "must not be empty"):
            digest_tree(self.root, ignore=[""])


class ManifestTests(TreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("b.txt", b"bravo")
        self.write("a/one.txt", b"one")
        self.tree = digest_tree(self.root)

    def document(self) -> dict:
        return json.loads(manifest_json(self.tree))

    def assert_rejected(self, document: object, message: str) -> None:
        with self.assertRaisesRegex(DigestError, message):
            parse_manifest(json.dumps(document))

    def test_manifest_structure(self) -> None:
        text = manifest_json(self.tree)
        self.assertTrue(text.endswith("}\n"))
        document = json.loads(text)
        self.assertEqual(document["version"], 1)
        self.assertEqual(document["algorithm"], "sha256")
        self.assertEqual(document["digest"], self.tree.digest)
        self.assertEqual(
            document["files"],
            [
                {"path": "a/one.txt", "size": 3, "sha256": hashlib.sha256(b"one").hexdigest()},
                {"path": "b.txt", "size": 5, "sha256": hashlib.sha256(b"bravo").hexdigest()},
            ],
        )

    def test_manifest_is_byte_stable(self) -> None:
        self.assertEqual(manifest_json(digest_tree(self.root)), manifest_json(self.tree))

    def test_round_trip(self) -> None:
        self.assertEqual(parse_manifest(manifest_json(self.tree)), self.tree)

    def test_empty_tree_round_trip(self) -> None:
        empty = TreeDigest(files=(), digest=hashlib.sha256(b"[]").hexdigest())
        self.assertEqual(parse_manifest(manifest_json(empty)), empty)

    def test_manifest_json_rejects_wrong_type(self) -> None:
        with self.assertRaisesRegex(DigestError, "expected TreeDigest, got dict"):
            manifest_json({})  # type: ignore[arg-type]

    def test_non_string_manifest(self) -> None:
        with self.assertRaisesRegex(DigestError, "manifest must be str, got bytes"):
            parse_manifest(b"{}")  # type: ignore[arg-type]

    def test_invalid_json(self) -> None:
        with self.assertRaisesRegex(DigestError, "not valid JSON"):
            parse_manifest("{not json")

    def test_non_object_manifest(self) -> None:
        self.assert_rejected([], "must be a JSON object")

    def test_missing_and_extra_keys(self) -> None:
        document = self.document()
        del document["digest"]
        self.assert_rejected(document, "manifest keys must be exactly")
        document = self.document()
        document["extra"] = 1
        self.assert_rejected(document, "manifest keys must be exactly")

    def test_unsupported_version(self) -> None:
        for version in (2, True, "1"):
            document = self.document()
            document["version"] = version
            self.assert_rejected(document, "unsupported manifest version")

    def test_unsupported_algorithm(self) -> None:
        document = self.document()
        document["algorithm"] = "md5"
        self.assert_rejected(document, "unsupported algorithm: 'md5'")

    def test_files_not_a_list(self) -> None:
        document = self.document()
        document["files"] = {}
        self.assert_rejected(document, "'files' must be a list")

    def test_malformed_records(self) -> None:
        good = self.document()["files"][0]
        cases = [
            ("not a record", r"files\[0\] must be a JSON object"),
            ({"path": "a"}, r"files\[0\] keys must be exactly"),
            ({**good, "path": ""}, r"files\[0\]\.path must be a non-empty string"),
            ({**good, "path": 7}, r"files\[0\]\.path must be a non-empty string"),
            ({**good, "path": "/abs"}, "normalized relative path"),
            ({**good, "path": "a/../b"}, "normalized relative path"),
            ({**good, "path": "a//b"}, "normalized relative path"),
            ({**good, "path": "./a"}, "normalized relative path"),
            ({**good, "size": -1}, r"files\[0\]\.size must be a non-negative integer"),
            ({**good, "size": 1.5}, "size must be a non-negative integer"),
            ({**good, "size": True}, "size must be a non-negative integer"),
            ({**good, "sha256": "ABC"}, r"files\[0\]\.sha256 must be 64 lowercase hex"),
            ({**good, "sha256": good["sha256"].upper()}, "64 lowercase hex"),
            ({**good, "sha256": None}, "64 lowercase hex"),
        ]
        for record, message in cases:
            with self.subTest(record=record):
                document = self.document()
                document["files"][0] = record
                self.assert_rejected(document, message)

    def test_unsorted_or_duplicate_paths(self) -> None:
        document = self.document()
        document["files"].reverse()
        self.assert_rejected(document, "unique and sorted")
        document = self.document()
        document["files"][1] = document["files"][0]
        self.assert_rejected(document, "unique and sorted")

    def test_malformed_digest(self) -> None:
        document = self.document()
        document["digest"] = "0" * 63
        self.assert_rejected(document, "manifest 'digest' must be 64 lowercase hex")

    def test_digest_mismatch(self) -> None:
        document = self.document()
        document["files"][0]["size"] += 1
        self.assert_rejected(document, "does not match its file records")


if __name__ == "__main__":
    unittest.main()
