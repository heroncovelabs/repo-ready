import dataclasses
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28a_artifact_digest_047 import (
    VARIANT,
    ArtifactDigestError,
    FileDigest,
    TreeDigest,
    digest_tree,
    parse_manifest_json,
    render_manifest_json,
)

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "tree"
        self.root.mkdir()

    def write(self, relative: str, data: bytes = b"") -> Path:
        path = self.root / relative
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
                FileDigest("a/c.txt", 0, EMPTY_SHA256),
                FileDigest("a/z.txt", 3, sha(b"zed")),
                FileDigest("b.txt", 3, sha(b"bee")),
            ),
        )
        self.assertEqual(tree.total_bytes, 6)

    def test_root_digest_is_over_path_and_content_records(self) -> None:
        self.write("x", b"1")
        self.write("y/z", b"2")
        expected = sha(
            b"x\0" + sha(b"1").encode() + b"\n" + b"y/z\0" + sha(b"2").encode() + b"\n"
        )
        self.assertEqual(digest_tree(self.root).root_sha256, expected)

    def test_empty_directory(self) -> None:
        (self.root / "empty_subdir").mkdir()
        tree = digest_tree(self.root)
        self.assertEqual(tree.files, ())
        self.assertEqual(tree.root_sha256, EMPTY_SHA256)
        self.assertEqual(tree.total_bytes, 0)

    def test_deterministic_and_accepts_str_root(self) -> None:
        self.write("one", b"1")
        self.write("two/three", b"3")
        self.assertEqual(digest_tree(self.root), digest_tree(str(self.root)))

    def test_digest_changes_with_content_and_name(self) -> None:
        self.write("f", b"a")
        before = digest_tree(self.root).root_sha256
        self.write("f", b"b")
        changed_content = digest_tree(self.root).root_sha256
        (self.root / "f").rename(self.root / "g")
        renamed = digest_tree(self.root).root_sha256
        self.assertEqual(len({before, changed_content, renamed}), 3)

    def test_large_file_spanning_chunks(self) -> None:
        data = bytes(range(256)) * 600  # larger than one read chunk
        self.write("big.bin", data)
        (entry,) = digest_tree(self.root).files
        self.assertEqual((entry.size, entry.sha256), (len(data), sha(data)))

    def test_ignore_by_basename_glob_and_directory_prune(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/mod.pyc", b"d")
        self.write("__pycache__/x.py", b"d")
        self.write("pkg/__pycache__/y.py", b"d")
        tree = digest_tree(self.root, ignore=["*.pyc", "__pycache__"])
        self.assertEqual([f.path for f in tree.files], ["keep.py"])

    def test_ignore_by_relative_path(self) -> None:
        self.write("build/out.txt", b"o")
        self.write("src/build/keep.txt", b"k")
        self.write("src/main.txt", b"m")
        tree = digest_tree(self.root, ignore=("build/out.txt", "src/main.*"))
        self.assertEqual([f.path for f in tree.files], ["src/build/keep.txt"])

    def test_ignore_is_case_sensitive(self) -> None:
        self.write("README.md", b"r")
        tree = digest_tree(self.root, ignore=["readme.md"])
        self.assertEqual([f.path for f in tree.files], ["README.md"])

    def test_ignore_accepts_generator(self) -> None:
        self.write("a.log", b"a")
        self.write("b.txt", b"b")
        tree = digest_tree(self.root, ignore=(p for p in ["*.log"]))
        self.assertEqual([f.path for f in tree.files], ["b.txt"])

    def test_results_are_frozen(self) -> None:
        self.write("f", b"x")
        tree = digest_tree(self.root)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            tree.root_sha256 = "0"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            tree.files[0].size = 9  # type: ignore[misc]


@unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
class TestSymlinkRejection(TreeTestCase):
    def test_rejects_file_symlink(self) -> None:
        target = self.write("real.txt", b"r")
        (self.root / "link.txt").symlink_to(target)
        with self.assertRaisesRegex(ArtifactDigestError, "symlinks are not allowed: link.txt"):
            digest_tree(self.root)

    def test_rejects_directory_symlink(self) -> None:
        self.write("real/f", b"r")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "loop").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ArtifactDigestError, "sub/loop"):
            digest_tree(self.root)

    def test_rejects_dangling_symlink(self) -> None:
        (self.root / "dangling").symlink_to(self.root / "missing")
        with self.assertRaisesRegex(ArtifactDigestError, "symlinks are not allowed"):
            digest_tree(self.root)

    def test_ignored_symlink_is_skipped(self) -> None:
        target = self.write("real.txt", b"r")
        (self.root / "link.lnk").symlink_to(target)
        tree = digest_tree(self.root, ignore=["*.lnk"])
        self.assertEqual([f.path for f in tree.files], ["real.txt"])

    def test_rejects_symlinked_root(self) -> None:
        link = self.root.parent / "root_link"
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ArtifactDigestError, "root is a symlink"):
            digest_tree(link)


class TestDigestTreeValidation(TreeTestCase):
    def test_root_must_exist(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "root does not exist"):
            digest_tree(self.root / "missing")

    def test_root_must_be_directory(self) -> None:
        path = self.write("file.txt", b"x")
        with self.assertRaisesRegex(ArtifactDigestError, "root is not a directory"):
            digest_tree(path)

    def test_root_type_and_empty(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "root must be a str or path, got int"):
            digest_tree(42)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ArtifactDigestError, "root must not be empty"):
            digest_tree("")

    def test_ignore_must_not_be_bare_string(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "iterable of pattern strings"):
            digest_tree(self.root, ignore="*.pyc")
        with self.assertRaisesRegex(ArtifactDigestError, "iterable of pattern strings"):
            digest_tree(self.root, ignore=None)  # type: ignore[arg-type]

    def test_invalid_patterns(self) -> None:
        cases = {
            "must be a str, got int": [3],
            "must not be blank": ["  "],
            "contains NUL": ["a\0b"],
            "must be relative": ["/abs"],
        }
        for message, ignore in cases.items():
            with self.subTest(message=message):
                with self.assertRaisesRegex(ArtifactDigestError, message):
                    digest_tree(self.root, ignore=ignore)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifos unsupported")
    def test_rejects_special_files(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(ArtifactDigestError, "unsupported file type: pipe"):
            digest_tree(self.root)


class TestManifestJson(TreeTestCase):
    def sample(self) -> TreeDigest:
        self.write("b.txt", b"bee")
        self.write("a/c.txt", b"see!")
        return digest_tree(self.root)

    def test_render_structure(self) -> None:
        tree = self.sample()
        text = render_manifest_json(tree)
        self.assertTrue(text.endswith("}\n"))
        data = json.loads(text)
        self.assertEqual(
            data,
            {
                "version": 1,
                "variant": VARIANT,
                "root_sha256": tree.root_sha256,
                "file_count": 2,
                "total_bytes": 7,
                "files": [
                    {"path": "a/c.txt", "size": 4, "sha256": sha(b"see!")},
                    {"path": "b.txt", "size": 3, "sha256": sha(b"bee")},
                ],
            },
        )
        self.assertEqual(list(data), sorted(data))

    def test_render_is_byte_stable(self) -> None:
        tree = self.sample()
        self.assertEqual(render_manifest_json(tree), render_manifest_json(digest_tree(self.root)))

    def test_round_trip(self) -> None:
        tree = self.sample()
        self.assertEqual(parse_manifest_json(render_manifest_json(tree)), tree)

    def test_round_trip_empty(self) -> None:
        tree = digest_tree(self.root)
        self.assertEqual(parse_manifest_json(render_manifest_json(tree)), tree)

    def test_render_rejects_non_tree(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "tree must be a TreeDigest, got dict"):
            render_manifest_json({})  # type: ignore[arg-type]


class TestParseManifestErrors(TreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("a", b"1")
        self.write("b", b"22")
        self.manifest = json.loads(render_manifest_json(digest_tree(self.root)))

    def assertRejected(self, data: object, message: str) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, message):
            parse_manifest_json(json.dumps(data))

    def test_not_text_or_not_json(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "manifest must be a str, got bytes"):
            parse_manifest_json(b"{}")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ArtifactDigestError, "not valid JSON"):
            parse_manifest_json("{")
        with self.assertRaisesRegex(ArtifactDigestError, "not valid JSON"):
            parse_manifest_json("")

    def test_top_level_shape(self) -> None:
        self.assertRejected([], "must be a JSON object")
        self.assertRejected({**self.manifest, "version": 2}, "unsupported manifest version: 2")
        self.assertRejected({**self.manifest, "files": {}}, "'files' must be a list")

    def test_malformed_records(self) -> None:
        good = self.manifest["files"][0]
        cases = {
            "record 0 must be an object": "nope",
            "record 0 has an invalid path": {**good, "path": ""},
            "record 0 path is not relative": {**good, "path": "../a"},
            "record 0 has an invalid size": {**good, "size": -1},
            "record 0 has an invalid sha256": {**good, "sha256": "ABC"},
        }
        for message, record in cases.items():
            with self.subTest(message=message):
                self.assertRejected({**self.manifest, "files": [record]}, message)

    def test_boolean_size_and_absolute_path_rejected(self) -> None:
        good = self.manifest["files"][0]
        self.assertRejected({**self.manifest, "files": [{**good, "size": True}]}, "invalid size")
        self.assertRejected({**self.manifest, "files": [{**good, "path": "/a"}]}, "not relative")

    def test_unsorted_or_duplicate_files(self) -> None:
        files = self.manifest["files"]
        self.assertRejected({**self.manifest, "files": files[::-1]}, "unique and sorted")
        self.assertRejected({**self.manifest, "files": [files[0], files[0]]}, "unique and sorted")

    def test_summary_mismatches(self) -> None:
        self.assertRejected({**self.manifest, "root_sha256": "0" * 64}, "root_sha256 does not match")
        self.assertRejected({**self.manifest, "file_count": 3}, "file_count does not match")
        self.assertRejected({**self.manifest, "total_bytes": 0}, "total_bytes does not match")


if __name__ == "__main__":
    unittest.main()
