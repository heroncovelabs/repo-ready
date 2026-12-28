import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready.d28a_artifact_digest_167 import (
    ArtifactDigestError,
    DirectoryDigest,
    FileDigest,
    hash_file,
    hash_tree,
    manifest_dict,
    manifest_to_json,
    parse_manifest,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _TmpCase(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name) / "tree"
        self.root.mkdir()

    def tearDown(self) -> None:
        self._td.cleanup()

    def write(self, rel: str, data: bytes = b"x") -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


class TestFileDigest(unittest.TestCase):
    def test_valid_record(self) -> None:
        f = FileDigest(path="a/b.txt", size=0, sha256=SHA_A)
        self.assertEqual((f.path, f.size, f.sha256), ("a/b.txt", 0, SHA_A))

    def test_is_frozen(self) -> None:
        f = FileDigest(path="a", size=1, sha256=SHA_A)
        with self.assertRaises(FrozenInstanceError):
            f.size = 2  # type: ignore[misc]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "non-empty"):
            FileDigest(path="", size=1, sha256=SHA_A)

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "non-empty string"):
            FileDigest(path=3, size=1, sha256=SHA_A)  # type: ignore[arg-type]

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "relative"):
            FileDigest(path="/etc/passwd", size=1, sha256=SHA_A)

    def test_rejects_dot_dot_component(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "relative"):
            FileDigest(path="a/../b", size=1, sha256=SHA_A)

    def test_rejects_dot_component(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "relative"):
            FileDigest(path="./a", size=1, sha256=SHA_A)

    def test_rejects_double_slash(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "relative"):
            FileDigest(path="a//b", size=1, sha256=SHA_A)

    def test_rejects_backslash(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "backslash"):
            FileDigest(path="a\\b", size=1, sha256=SHA_A)

    def test_rejects_nul_in_path(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "NUL"):
            FileDigest(path="a\x00b", size=1, sha256=SHA_A)

    def test_rejects_negative_size(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "non-negative"):
            FileDigest(path="a", size=-1, sha256=SHA_A)

    def test_rejects_bool_size(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "non-negative"):
            FileDigest(path="a", size=True, sha256=SHA_A)

    def test_rejects_float_size(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "non-negative"):
            FileDigest(path="a", size=1.0, sha256=SHA_A)  # type: ignore[arg-type]

    def test_rejects_short_sha(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "64 lowercase hex"):
            FileDigest(path="a", size=1, sha256="abc")

    def test_rejects_uppercase_sha(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "64 lowercase hex"):
            FileDigest(path="a", size=1, sha256="A" * 64)


class TestHashFile(_TmpCase):
    def test_hashes_content_and_size(self) -> None:
        self.write("f.bin", b"hello")
        rec = hash_file(self.root / "f.bin")
        self.assertEqual(rec, FileDigest(path="f.bin", size=5, sha256=sha(b"hello")))

    def test_record_path_override(self) -> None:
        self.write("f.bin", b"hi")
        rec = hash_file(self.root / "f.bin", record_path="x/y.bin")
        self.assertEqual(rec.path, "x/y.bin")

    def test_empty_file(self) -> None:
        self.write("e", b"")
        rec = hash_file(str(self.root / "e"))
        self.assertEqual((rec.size, rec.sha256), (0, sha(b"")))

    def test_larger_than_chunk_size(self) -> None:
        data = b"z" * (3 * (1 << 16) + 7)
        self.write("big", data)
        rec = hash_file(self.root / "big")
        self.assertEqual((rec.size, rec.sha256), (len(data), sha(data)))

    def test_missing_file_rejected(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "not a regular file"):
            hash_file(self.root / "nope")

    def test_directory_rejected(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "not a regular file"):
            hash_file(self.root)

    def test_symlink_rejected(self) -> None:
        self.write("real", b"r")
        os.symlink(self.root / "real", self.root / "link")
        with self.assertRaisesRegex(ArtifactDigestError, "symlink"):
            hash_file(self.root / "link")

    def test_bad_argument_types(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "str or PathLike"):
            hash_file(42)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ArtifactDigestError, "non-empty"):
            hash_file("")


class TestHashTree(_TmpCase):
    def test_happy_path_records_sorted_and_digest_matches(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.txt", b"zed")
        self.write("a/c.txt", b"cee")
        result = hash_tree(self.root)
        self.assertEqual(
            [f.path for f in result.files], ["a/c.txt", "a/z.txt", "b.txt"]
        )
        self.assertEqual(result.files[0], FileDigest("a/c.txt", 3, sha(b"cee")))
        expected = hashlib.sha256()
        for f in result.files:
            expected.update(f"{f.path}\x00{f.size}\x00{f.sha256}\n".encode())
        self.assertEqual(result.digest, expected.hexdigest())

    def test_deterministic_across_calls(self) -> None:
        self.write("one", b"1")
        self.write("d/two", b"2")
        self.assertEqual(hash_tree(self.root), hash_tree(self.root))

    def test_content_change_changes_digest(self) -> None:
        self.write("f", b"v1")
        before = hash_tree(self.root).digest
        self.write("f", b"v2")
        self.assertNotEqual(before, hash_tree(self.root).digest)

    def test_rename_changes_digest(self) -> None:
        self.write("f", b"same")
        before = hash_tree(self.root).digest
        (self.root / "f").rename(self.root / "g")
        self.assertNotEqual(before, hash_tree(self.root).digest)

    def test_empty_directory(self) -> None:
        result = hash_tree(self.root)
        self.assertEqual(result.files, ())
        self.assertEqual(result.digest, sha(b""))

    def test_empty_subdirectories_contribute_nothing(self) -> None:
        (self.root / "empty" / "deeper").mkdir(parents=True)
        self.assertEqual(hash_tree(self.root).files, ())

    def test_ignore_exact_basename(self) -> None:
        self.write("keep.txt", b"k")
        self.write("skip.pyc", b"s")
        result = hash_tree(self.root, ignore_patterns=["*.pyc"])
        self.assertEqual([f.path for f in result.files], ["keep.txt"])

    def test_ignore_pattern_on_relative_path(self) -> None:
        self.write("src/a.py", b"a")
        self.write("docs/a.py", b"b")
        result = hash_tree(self.root, ignore_patterns=["docs/*"])
        self.assertEqual([f.path for f in result.files], ["src/a.py"])

    def test_ignored_directory_is_pruned(self) -> None:
        self.write("__cache__/x", b"x")
        self.write("__cache__/deep/y", b"y")
        self.write("main", b"m")
        result = hash_tree(self.root, ignore_patterns=["__cache__"])
        self.assertEqual([f.path for f in result.files], ["main"])

    def test_ignore_does_not_change_other_digests(self) -> None:
        self.write("a", b"a")
        self.write("junk", b"j")
        full = hash_tree(self.root)
        filtered = hash_tree(self.root, ignore_patterns=["junk"])
        self.assertNotEqual(full.digest, filtered.digest)
        self.assertEqual(filtered, hash_tree(self.root, ignore_patterns=("junk",)))

    def test_ignored_symlink_is_not_an_error(self) -> None:
        self.write("real", b"r")
        os.symlink(self.root / "real", self.root / "skipme")
        result = hash_tree(self.root, ignore_patterns=["skipme"])
        self.assertEqual([f.path for f in result.files], ["real"])

    def test_nonignored_symlink_rejected(self) -> None:
        self.write("real", b"r")
        os.symlink(self.root / "real", self.root / "link")
        with self.assertRaisesRegex(ArtifactDigestError, "symlink not allowed: 'link'"):
            hash_tree(self.root)

    def test_symlinked_directory_rejected(self) -> None:
        other = self.root.parent / "other"
        other.mkdir()
        (other / "f").write_bytes(b"f")
        os.symlink(other, self.root / "linkdir")
        with self.assertRaisesRegex(ArtifactDigestError, "symlink not allowed"):
            hash_tree(self.root)

    def test_symlink_root_rejected(self) -> None:
        link = self.root.parent / "rootlink"
        os.symlink(self.root, link)
        with self.assertRaisesRegex(ArtifactDigestError, "is a symlink"):
            hash_tree(link)

    def test_fifo_rejected(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo unavailable")
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(ArtifactDigestError, "unsupported special file"):
            hash_tree(self.root)

    def test_missing_root_rejected(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "does not exist"):
            hash_tree(self.root / "missing")

    def test_file_root_rejected(self) -> None:
        self.write("f")
        with self.assertRaisesRegex(ArtifactDigestError, "not a directory"):
            hash_tree(self.root / "f")

    def test_invalid_root_types(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "str or PathLike"):
            hash_tree(None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ArtifactDigestError, "non-empty"):
            hash_tree("")

    def test_ignore_patterns_none_equals_empty(self) -> None:
        self.write("f", b"f")
        self.assertEqual(hash_tree(self.root, None), hash_tree(self.root, []))

    def test_ignore_patterns_rejects_single_string(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "not a single string"):
            hash_tree(self.root, ignore_patterns="*.pyc")  # type: ignore[arg-type]

    def test_ignore_patterns_rejects_non_iterable(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "iterable"):
            hash_tree(self.root, ignore_patterns=5)  # type: ignore[arg-type]

    def test_ignore_pattern_must_be_nonempty_str(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "non-empty string"):
            hash_tree(self.root, ignore_patterns=[""])
        with self.assertRaisesRegex(ArtifactDigestError, "non-empty string"):
            hash_tree(self.root, ignore_patterns=["   "])
        with self.assertRaisesRegex(ArtifactDigestError, "non-empty string"):
            hash_tree(self.root, ignore_patterns=[1])  # type: ignore[list-item]

    def test_ignore_pattern_rejects_nul(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "NUL"):
            hash_tree(self.root, ignore_patterns=["a\x00"])

    def test_filename_with_backslash_rejected(self) -> None:
        self.write("bad\\name", b"x")
        with self.assertRaisesRegex(ArtifactDigestError, "backslash"):
            hash_tree(self.root)


class TestManifest(_TmpCase):
    def test_roundtrip(self) -> None:
        self.write("a/b", b"bb")
        self.write("c", b"")
        original = hash_tree(self.root)
        text = manifest_to_json(original)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(parse_manifest(text), original)

    def test_json_is_canonical_and_sorted(self) -> None:
        self.write("z", b"1")
        self.write("a", b"2")
        data = json.loads(manifest_to_json(hash_tree(self.root)))
        self.assertEqual(
            set(data), {"version", "algorithm", "digest", "files"}
        )
        self.assertEqual([f["path"] for f in data["files"]], ["a", "z"])
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["algorithm"], "sha256")

    def test_manifest_dict_shape(self) -> None:
        d = DirectoryDigest(files=(FileDigest("p", 2, SHA_A),), digest=_agg([("p", 2, SHA_A)]))
        self.assertEqual(
            manifest_dict(d)["files"], [{"path": "p", "size": 2, "sha256": SHA_A}]
        )

    def test_manifest_to_json_rejects_non_digest(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "DirectoryDigest"):
            manifest_to_json({"files": []})  # type: ignore[arg-type]

    def test_manifest_output_is_byte_identical_for_same_tree(self) -> None:
        self.write("x/y", b"data")
        self.assertEqual(
            manifest_to_json(hash_tree(self.root)), manifest_to_json(hash_tree(self.root))
        )


def _agg(rows: list[tuple[str, int, str]]) -> str:
    h = hashlib.sha256()
    for p, s, d in rows:
        h.update(f"{p}\x00{s}\x00{d}\n".encode())
    return h.hexdigest()


def _doc(files: object = None, **overrides: object) -> str:
    body: dict[str, object] = {
        "version": 1,
        "algorithm": "sha256",
        "digest": _agg([("a", 1, SHA_A)]),
        "files": [{"path": "a", "size": 1, "sha256": SHA_A}] if files is None else files,
    }
    body.update(overrides)
    return json.dumps(body)


class TestParseManifestErrors(unittest.TestCase):
    def test_valid_document_parses(self) -> None:
        d = parse_manifest(_doc())
        self.assertEqual(d.files, (FileDigest("a", 1, SHA_A),))

    def test_invalid_json(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "not valid JSON"):
            parse_manifest("{nope")

    def test_non_str_input(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "must be a str"):
            parse_manifest(b"{}")  # type: ignore[arg-type]

    def test_top_level_not_object(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "JSON object"):
            parse_manifest("[1, 2]")

    def test_wrong_version(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "version"):
            parse_manifest(_doc(version=2))

    def test_bool_version_rejected(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "version"):
            parse_manifest(_doc(version=True))

    def test_wrong_algorithm(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "algorithm"):
            parse_manifest(_doc(algorithm="md5"))

    def test_files_not_list(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "must be a list"):
            parse_manifest(_doc(files={"a": 1}))

    def test_record_not_object(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "record 0"):
            parse_manifest(_doc(files=["a"]))

    def test_record_missing_key(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "exactly path, size, sha256"):
            parse_manifest(_doc(files=[{"path": "a", "size": 1}]))

    def test_record_extra_key(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "exactly path, size, sha256"):
            parse_manifest(_doc(files=[{"path": "a", "size": 1, "sha256": SHA_A, "x": 1}]))

    def test_record_bad_path(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "relative"):
            parse_manifest(_doc(files=[{"path": "../a", "size": 1, "sha256": SHA_A}]))

    def test_record_bad_size(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "non-negative"):
            parse_manifest(_doc(files=[{"path": "a", "size": "1", "sha256": SHA_A}]))

    def test_record_bad_sha(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "64 lowercase hex"):
            parse_manifest(_doc(files=[{"path": "a", "size": 1, "sha256": "zz"}]))

    def test_unsorted_files_rejected(self) -> None:
        files = [
            {"path": "b", "size": 1, "sha256": SHA_A},
            {"path": "a", "size": 1, "sha256": SHA_A},
        ]
        with self.assertRaisesRegex(ArtifactDigestError, "sorted"):
            parse_manifest(_doc(files=files))

    def test_duplicate_paths_rejected(self) -> None:
        files = [
            {"path": "a", "size": 1, "sha256": SHA_A},
            {"path": "a", "size": 1, "sha256": SHA_A},
        ]
        with self.assertRaisesRegex(ArtifactDigestError, "unique"):
            parse_manifest(_doc(files=files))

    def test_digest_missing(self) -> None:
        text = json.dumps({"version": 1, "algorithm": "sha256", "files": []})
        with self.assertRaisesRegex(ArtifactDigestError, "'digest' must be a string"):
            parse_manifest(text)

    def test_digest_mismatch_rejected(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "does not match"):
            parse_manifest(_doc(digest=SHA_B))

    def test_empty_manifest_roundtrip(self) -> None:
        d = parse_manifest(_doc(files=[], digest=sha(b"")))
        self.assertEqual(d.files, ())


class TestDirectoryDigestValidation(unittest.TestCase):
    def test_files_must_be_tuple(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "tuple"):
            DirectoryDigest(files=[], digest=sha(b""))  # type: ignore[arg-type]

    def test_files_must_be_file_digests(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "FileDigest"):
            DirectoryDigest(files=("a",), digest=sha(b""))  # type: ignore[arg-type]

    def test_digest_must_be_hex(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "tree digest"):
            DirectoryDigest(files=(), digest="nothex")

    def test_digest_must_match_files(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "does not match"):
            DirectoryDigest(files=(), digest=SHA_A)


if __name__ == "__main__":
    unittest.main()
