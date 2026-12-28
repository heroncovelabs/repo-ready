import dataclasses
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28a_artifact_digest_007 import (
    ArtifactDigestError,
    ArtifactManifest,
    FileDigest,
    compute_artifact_digest,
    manifest_from_dict,
    manifest_to_dict,
    manifest_to_json,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(root: Path, rel: str, data: bytes = b"x") -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()


class TestHappyPath(TempTreeCase):
    def test_hashes_files_with_size_and_sha256(self) -> None:
        write(self.root, "a.txt", b"hello")
        write(self.root, "sub/b.bin", b"\x00\x01")
        manifest = compute_artifact_digest(self.root)
        self.assertEqual(
            manifest.files,
            (
                FileDigest(path="a.txt", size=5, sha256=sha(b"hello")),
                FileDigest(path="sub/b.bin", size=2, sha256=sha(b"\x00\x01")),
            ),
        )
        self.assertEqual(manifest.algorithm, "sha256")
        self.assertEqual(manifest.ignore_patterns, ())

    def test_same_tree_gives_same_manifest_and_json(self) -> None:
        write(self.root, "x/1.txt", b"1")
        write(self.root, "y.txt", b"2")
        first = compute_artifact_digest(self.root)
        second = compute_artifact_digest(self.root)
        self.assertEqual(first, second)
        self.assertEqual(manifest_to_json(first), manifest_to_json(second))

    def test_tree_hash_independent_of_creation_order(self) -> None:
        other = Path(self.root.parent) / "other"
        other.mkdir()
        write(self.root, "a", b"A")
        write(self.root, "b", b"B")
        write(other, "b", b"B")
        write(other, "a", b"A")
        self.assertEqual(
            compute_artifact_digest(self.root).tree_sha256,
            compute_artifact_digest(other).tree_sha256,
        )

    def test_tree_hash_changes_with_content(self) -> None:
        write(self.root, "a", b"A")
        before = compute_artifact_digest(self.root).tree_sha256
        write(self.root, "a", b"B")
        self.assertNotEqual(before, compute_artifact_digest(self.root).tree_sha256)

    def test_tree_hash_changes_with_path_rename(self) -> None:
        write(self.root, "a", b"same")
        before = compute_artifact_digest(self.root).tree_sha256
        os.rename(self.root / "a", self.root / "b")
        self.assertNotEqual(before, compute_artifact_digest(self.root).tree_sha256)

    def test_files_sorted_by_path(self) -> None:
        for name in ["b.txt", "a/z.txt", "a.txt", "a/0.txt", "B.txt"]:
            write(self.root, name)
        paths = [f.path for f in compute_artifact_digest(self.root).files]
        self.assertEqual(paths, ["B.txt", "a.txt", "a/0.txt", "a/z.txt", "b.txt"])

    def test_nested_directories_use_posix_paths(self) -> None:
        write(self.root, "one/two/three.txt", b"deep")
        paths = [f.path for f in compute_artifact_digest(self.root).files]
        self.assertEqual(paths, ["one/two/three.txt"])

    def test_accepts_path_like_root(self) -> None:
        write(self.root, "a", b"A")
        self.assertEqual(len(compute_artifact_digest(self.root).files), 1)
        self.assertEqual(len(compute_artifact_digest(str(self.root)).files), 1)


class TestEdgeCases(TempTreeCase):
    def test_empty_directory(self) -> None:
        manifest = compute_artifact_digest(self.root)
        self.assertEqual(manifest.files, ())
        self.assertEqual(manifest.tree_sha256, hashlib.sha256(b"").hexdigest())

    def test_empty_file_boundary(self) -> None:
        write(self.root, "empty", b"")
        (file,) = compute_artifact_digest(self.root).files
        self.assertEqual(file, FileDigest(path="empty", size=0, sha256=EMPTY_SHA))

    def test_directories_without_files_are_not_listed(self) -> None:
        (self.root / "d" / "e").mkdir(parents=True)
        self.assertEqual(compute_artifact_digest(self.root).files, ())

    def test_large_file_is_streamed_in_chunks(self) -> None:
        data = b"ab" * (1 << 17) + b"c"
        write(self.root, "big", data)
        (file,) = compute_artifact_digest(self.root).files
        self.assertEqual(file.size, len(data))
        self.assertEqual(file.sha256, sha(data))

    def test_ignore_pattern_matches_name_anywhere(self) -> None:
        write(self.root, "keep.txt")
        write(self.root, "a/.DS_Store")
        write(self.root, "a/b/.DS_Store")
        manifest = compute_artifact_digest(self.root, [".DS_Store"])
        self.assertEqual([f.path for f in manifest.files], ["keep.txt"])
        self.assertEqual(manifest.ignore_patterns, (".DS_Store",))

    def test_ignore_pattern_matches_relative_path(self) -> None:
        write(self.root, "build/out.o")
        write(self.root, "src/build/keep.o")
        manifest = compute_artifact_digest(self.root, ["build/*"])
        self.assertEqual([f.path for f in manifest.files], ["src/build/keep.o"])

    def test_ignored_directory_is_pruned(self) -> None:
        write(self.root, "cache/x/y/z.pyc")
        write(self.root, "a.py")
        manifest = compute_artifact_digest(self.root, ["cache"])
        self.assertEqual([f.path for f in manifest.files], ["a.py"])

    def test_ignore_patterns_normalized_sorted_and_deduped(self) -> None:
        write(self.root, "a.txt")
        manifest = compute_artifact_digest(self.root, ["*.log", "*.tmp", "*.log"])
        self.assertEqual(manifest.ignore_patterns, ("*.log", "*.tmp"))

    def test_ignore_pattern_order_does_not_change_tree_hash(self) -> None:
        write(self.root, "a.txt")
        write(self.root, "b.log")
        first = compute_artifact_digest(self.root, ["*.log", "*.tmp"])
        second = compute_artifact_digest(self.root, ("*.tmp", "*.log"))
        self.assertEqual(first, second)

    def test_ignored_file_does_not_affect_tree_hash(self) -> None:
        write(self.root, "a.txt", b"A")
        base = compute_artifact_digest(self.root, ["*.log"]).tree_sha256
        write(self.root, "noise.log", b"changes")
        self.assertEqual(compute_artifact_digest(self.root, ["*.log"]).tree_sha256, base)

    def test_ignore_pattern_is_case_sensitive(self) -> None:
        write(self.root, "README.MD")
        manifest = compute_artifact_digest(self.root, ["*.md"])
        self.assertEqual([f.path for f in manifest.files], ["README.MD"])

    def test_all_files_ignored_gives_empty_manifest(self) -> None:
        write(self.root, "a.log")
        manifest = compute_artifact_digest(self.root, ["*.log"])
        self.assertEqual(manifest.files, ())
        self.assertEqual(manifest.tree_sha256, EMPTY_SHA)

    def test_no_side_effects_on_tree(self) -> None:
        write(self.root, "a.txt", b"A")
        before = sorted(str(p) for p in self.root.rglob("*"))
        compute_artifact_digest(self.root, ["*.x"])
        self.assertEqual(sorted(str(p) for p in self.root.rglob("*")), before)


class TestSymlinkRejection(TempTreeCase):
    def setUp(self) -> None:
        super().setUp()
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unsupported")

    def test_rejects_symlink_to_file(self) -> None:
        write(self.root, "real.txt", b"r")
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        with self.assertRaisesRegex(ArtifactDigestError, "symbolic link rejected: 'link.txt'"):
            compute_artifact_digest(self.root)

    def test_rejects_symlink_to_directory(self) -> None:
        write(self.root, "d/inner.txt")
        os.symlink(self.root / "d", self.root / "dlink")
        with self.assertRaisesRegex(ArtifactDigestError, "symbolic link rejected: 'dlink'"):
            compute_artifact_digest(self.root)

    def test_rejects_dangling_symlink(self) -> None:
        os.symlink(self.root / "missing", self.root / "dangling")
        with self.assertRaisesRegex(ArtifactDigestError, "symbolic link rejected"):
            compute_artifact_digest(self.root)

    def test_rejects_symlink_nested_in_subdirectory(self) -> None:
        write(self.root, "sub/ok.txt")
        os.symlink(self.root / "sub" / "ok.txt", self.root / "sub" / "alias")
        with self.assertRaisesRegex(ArtifactDigestError, "'sub/alias'"):
            compute_artifact_digest(self.root)

    def test_ignored_symlink_is_not_inspected(self) -> None:
        os.symlink(self.root / "missing", self.root / "skip.lnk")
        manifest = compute_artifact_digest(self.root, ["*.lnk"])
        self.assertEqual(manifest.files, ())

    def test_symlink_root_rejected(self) -> None:
        real = self.root.parent / "real"
        real.mkdir()
        link = self.root.parent / "linkroot"
        os.symlink(real, link)
        with self.assertRaisesRegex(ArtifactDigestError, "root .* is a symbolic link"):
            compute_artifact_digest(link)


class TestInvalidInput(TempTreeCase):
    def test_root_must_be_path_like(self) -> None:
        for bad in (None, 42, b"/tmp", ["/tmp"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ArtifactDigestError, "root must be"):
                compute_artifact_digest(bad)  # type: ignore[arg-type]

    def test_root_must_exist(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "cannot be accessed"):
            compute_artifact_digest(self.root / "nope")

    def test_root_must_be_directory(self) -> None:
        write(self.root, "f.txt")
        with self.assertRaisesRegex(ArtifactDigestError, "is not a directory"):
            compute_artifact_digest(self.root / "f.txt")

    def test_ignore_patterns_cannot_be_plain_string(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "not a string"):
            compute_artifact_digest(self.root, "*.log")  # type: ignore[arg-type]

    def test_ignore_patterns_must_be_iterable(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "iterable"):
            compute_artifact_digest(self.root, 5)  # type: ignore[arg-type]

    def test_ignore_pattern_must_be_str(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "non-empty string"):
            compute_artifact_digest(self.root, [3])  # type: ignore[list-item]

    def test_empty_ignore_pattern_rejected(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaisesRegex(ArtifactDigestError, "non-empty"):
                compute_artifact_digest(self.root, [bad])

    def test_ignore_pattern_with_nul_rejected(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "NUL or backslash"):
            compute_artifact_digest(self.root, ["a\x00b"])

    def test_ignore_pattern_absolute_rejected(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "must be relative"):
            compute_artifact_digest(self.root, ["/abs"])

    def test_ignore_pattern_surrounding_whitespace_rejected(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "surrounding whitespace"):
            compute_artifact_digest(self.root, [" *.log"])

    def test_unreadable_file_reports_relative_name(self) -> None:
        if os.name != "posix" or os.geteuid() == 0:
            self.skipTest("needs non-root POSIX permissions")
        write(self.root, "locked.txt", b"x")
        os.chmod(self.root / "locked.txt", 0)
        self.addCleanup(os.chmod, self.root / "locked.txt", 0o644)
        with self.assertRaisesRegex(ArtifactDigestError, "'locked.txt'"):
            compute_artifact_digest(self.root)

    def test_special_file_rejected(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo unsupported")
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(ArtifactDigestError, "special file rejected: 'pipe'"):
            compute_artifact_digest(self.root)


class TestFileDigestValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = FileDigest(path="a/b.txt", size=0, sha256=EMPTY_SHA)
        self.assertEqual(record.path, "a/b.txt")

    def test_rejects_bad_paths(self) -> None:
        for bad in ("", "/abs", "a//b", "a/../b", "./a", "a\\b", "a\x00b", "a/"):
            with self.subTest(path=bad), self.assertRaises(ArtifactDigestError):
                FileDigest(path=bad, size=0, sha256=EMPTY_SHA)

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "path must be"):
            FileDigest(path=None, size=0, sha256=EMPTY_SHA)  # type: ignore[arg-type]

    def test_rejects_bad_size(self) -> None:
        for bad in (-1, True, 1.5, "3"):
            with self.subTest(size=bad), self.assertRaisesRegex(ArtifactDigestError, "size must be"):
                FileDigest(path="a", size=bad, sha256=EMPTY_SHA)  # type: ignore[arg-type]

    def test_rejects_bad_sha(self) -> None:
        for bad in ("", "ABCD" * 16, "g" * 64, EMPTY_SHA[:-1], None):
            with self.subTest(sha=bad), self.assertRaisesRegex(ArtifactDigestError, "sha256 must be"):
                FileDigest(path="a", size=0, sha256=bad)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        record = FileDigest(path="a", size=0, sha256=EMPTY_SHA)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.size = 1  # type: ignore[misc]


class TestManifestValidation(unittest.TestCase):
    def test_rejects_unsorted_files(self) -> None:
        files = (
            FileDigest(path="b", size=0, sha256=EMPTY_SHA),
            FileDigest(path="a", size=0, sha256=EMPTY_SHA),
        )
        with self.assertRaisesRegex(ArtifactDigestError, "sorted by path"):
            ArtifactManifest(files=files, tree_sha256=_tree(files))

    def test_rejects_duplicate_paths(self) -> None:
        files = (
            FileDigest(path="a", size=0, sha256=EMPTY_SHA),
            FileDigest(path="a", size=0, sha256=EMPTY_SHA),
        )
        with self.assertRaisesRegex(ArtifactDigestError, "no duplicates"):
            ArtifactManifest(files=files, tree_sha256=_tree(files))

    def test_rejects_tree_hash_mismatch(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "tree_sha256 does not match"):
            ArtifactManifest(tree_sha256="0" * 64)

    def test_rejects_unknown_algorithm(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "unsupported algorithm"):
            ArtifactManifest(tree_sha256=_tree(()), algorithm="md5")


class TestJsonManifest(TempTreeCase):
    def test_json_is_deterministic_and_round_trips(self) -> None:
        write(self.root, "b.txt", b"B")
        write(self.root, "a/c.txt", b"C")
        manifest = compute_artifact_digest(self.root, ["*.log"])
        text = manifest_to_json(manifest)
        self.assertEqual(text, manifest_to_json(compute_artifact_digest(self.root, ["*.log"])))
        self.assertTrue(text.endswith("\n"))
        data = json.loads(text)
        self.assertEqual(data["files"][0]["path"], "a/c.txt")
        self.assertEqual(data["files"][1]["sha256"], sha(b"B"))
        self.assertEqual(data["ignore_patterns"], ["*.log"])
        self.assertEqual(manifest_from_dict(data), manifest)

    def test_dict_shape(self) -> None:
        write(self.root, "a", b"A")
        data = manifest_to_dict(compute_artifact_digest(self.root))
        self.assertEqual(
            set(data), {"version", "algorithm", "tree_sha256", "ignore_patterns", "files"}
        )
        self.assertEqual(data["files"], [{"path": "a", "size": 1, "sha256": sha(b"A")}])

    def test_to_dict_rejects_non_manifest(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "must be an ArtifactManifest"):
            manifest_to_dict({"files": []})  # type: ignore[arg-type]

    def test_from_dict_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "must be a mapping"):
            manifest_from_dict([])  # type: ignore[arg-type]

    def test_from_dict_reports_missing_and_extra_keys(self) -> None:
        data = manifest_to_dict(ArtifactManifest(tree_sha256=_tree(())))
        del data["files"]
        data["extra"] = 1
        with self.assertRaisesRegex(ArtifactDigestError, "missing=\\['files'\\] extra=\\['extra'\\]"):
            manifest_from_dict(data)

    def test_from_dict_rejects_bad_version(self) -> None:
        for bad in (2, True, "1"):
            data = manifest_to_dict(ArtifactManifest(tree_sha256=_tree(())))
            data["version"] = bad
            with self.subTest(version=bad), self.assertRaisesRegex(ArtifactDigestError, "version"):
                manifest_from_dict(data)

    def test_from_dict_rejects_malformed_file_record(self) -> None:
        base = manifest_to_dict(ArtifactManifest(tree_sha256=_tree(())))
        bad_records = [
            "not-a-dict",
            {"path": "a", "size": 0},
            {"path": "a", "size": 0, "sha256": EMPTY_SHA, "extra": 1},
            {"path": 7, "size": 0, "sha256": EMPTY_SHA},
            {"path": "a", "size": -3, "sha256": EMPTY_SHA},
            {"path": "a", "size": 0, "sha256": "nothex"},
        ]
        for record in bad_records:
            data = dict(base, files=[record])
            with self.subTest(record=record), self.assertRaises(ArtifactDigestError):
                manifest_from_dict(data)

    def test_from_dict_rejects_non_list_fields(self) -> None:
        base = manifest_to_dict(ArtifactManifest(tree_sha256=_tree(())))
        for key, value in (("files", {}), ("ignore_patterns", "*.log")):
            with self.subTest(key=key), self.assertRaisesRegex(ArtifactDigestError, f"{key} must be a list"):
                manifest_from_dict(dict(base, **{key: value}))

    def test_from_dict_rejects_bad_tree_hash(self) -> None:
        base = manifest_to_dict(ArtifactManifest(tree_sha256=_tree(())))
        with self.assertRaisesRegex(ArtifactDigestError, "tree_sha256 must be"):
            manifest_from_dict(dict(base, tree_sha256=None))

    def test_from_dict_rejects_tampered_record(self) -> None:
        write(self.root, "a", b"A")
        data = manifest_to_dict(compute_artifact_digest(self.root))
        data["files"][0]["sha256"] = sha(b"tampered")
        with self.assertRaisesRegex(ArtifactDigestError, "tree_sha256 does not match"):
            manifest_from_dict(data)


def _tree(files: tuple[FileDigest, ...]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.path}\0{f.sha256}\0{f.size}\n".encode("utf-8"))
    return h.hexdigest()


if __name__ == "__main__":
    unittest.main()
