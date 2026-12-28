import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28a_artifact_digest_077 import (
    ArtifactDigestError,
    DirectoryDigest,
    FileDigest,
    SymlinkRejectedError,
    hash_directory,
    parse_manifest,
    render_manifest,
)

H = "a" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()

    def write(self, rel: str, data: bytes = b"x") -> None:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


class TestFileDigestValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        item = FileDigest(path="a/b.txt", size=0, sha256=H)
        self.assertEqual(item.path, "a/b.txt")

    def test_rejects_bad_paths(self) -> None:
        for path in ("", "/abs", "a/../b", "a//b", "./a", "a\\b", "a\nb", "a/", "a\tb"):
            with self.subTest(path=path):
                with self.assertRaises(ArtifactDigestError):
                    FileDigest(path=path, size=1, sha256=H)

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(ArtifactDigestError):
            FileDigest(path=None, size=1, sha256=H)  # type: ignore[arg-type]

    def test_rejects_bad_size(self) -> None:
        for size in (-1, True, 1.0, "1"):
            with self.subTest(size=size):
                with self.assertRaises(ArtifactDigestError):
                    FileDigest(path="a", size=size, sha256=H)  # type: ignore[arg-type]

    def test_rejects_bad_sha256(self) -> None:
        for value in ("A" * 64, "a" * 63, "g" * 64, "", 5):
            with self.subTest(value=value):
                with self.assertRaises(ArtifactDigestError):
                    FileDigest(path="a", size=1, sha256=value)  # type: ignore[arg-type]


class TestDirectoryDigestValidation(unittest.TestCase):
    def test_empty_digest_is_valid(self) -> None:
        d = DirectoryDigest()
        self.assertEqual(d.files, ())
        self.assertEqual(d.total_size, 0)
        self.assertEqual(d.tree_sha256, sha(b""))

    def test_rejects_unsorted_files(self) -> None:
        with self.assertRaises(ArtifactDigestError):
            DirectoryDigest(files=(FileDigest("b", 1, H), FileDigest("a", 1, H)))

    def test_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(ArtifactDigestError):
            DirectoryDigest(files=(FileDigest("a", 1, H), FileDigest("a", 2, H)))

    def test_rejects_non_filedigest_items(self) -> None:
        with self.assertRaises(ArtifactDigestError):
            DirectoryDigest(files=({"path": "a"},))  # type: ignore[arg-type]

    def test_rejects_bad_ignore_pattern(self) -> None:
        for pattern in ("", "   ", "/abs", "a\nb", 3):
            with self.subTest(pattern=pattern):
                with self.assertRaises(ArtifactDigestError):
                    DirectoryDigest(ignore_patterns=(pattern,))  # type: ignore[arg-type]

    def test_tree_sha256_matches_canonical_records(self) -> None:
        d = DirectoryDigest(files=(FileDigest("a", 3, H), FileDigest("b/c", 0, H)))
        expected = sha(f"a\t3\t{H}\nb/c\t0\t{H}\n".encode())
        self.assertEqual(d.tree_sha256, expected)
        self.assertEqual(d.total_size, 3)


class TestHashDirectoryHappyPath(TempTreeCase):
    def test_hashes_files_with_sorted_relative_paths(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/nested.txt", b"nested")
        self.write("a/z.txt", b"")
        result = hash_directory(self.root)
        self.assertEqual(
            [(f.path, f.size, f.sha256) for f in result.files],
            [
                ("a/nested.txt", 6, sha(b"nested")),
                ("a/z.txt", 0, sha(b"")),
                ("b.txt", 3, sha(b"bee")),
            ],
        )
        self.assertEqual(result.total_size, 9)

    def test_deterministic_across_repeated_calls(self) -> None:
        self.write("x/1", b"1")
        self.write("y/2", b"2")
        self.assertEqual(hash_directory(self.root), hash_directory(self.root))

    def test_content_change_changes_tree_hash(self) -> None:
        self.write("f", b"one")
        before = hash_directory(self.root).tree_sha256
        self.write("f", b"two")
        self.assertNotEqual(hash_directory(self.root).tree_sha256, before)

    def test_path_only_rename_changes_tree_hash(self) -> None:
        self.write("f", b"same")
        before = hash_directory(self.root).tree_sha256
        os.rename(self.root / "f", self.root / "g")
        self.assertNotEqual(hash_directory(self.root).tree_sha256, before)

    def test_empty_directory(self) -> None:
        result = hash_directory(self.root)
        self.assertEqual(result.files, ())
        self.assertEqual(result.tree_sha256, sha(b""))

    def test_accepts_str_and_pathlike_root(self) -> None:
        self.write("f", b"d")
        self.assertEqual(hash_directory(str(self.root)), hash_directory(self.root))

    def test_large_file_boundary(self) -> None:
        payload = b"q" * ((1 << 16) + 17)
        self.write("big", payload)
        (item,) = hash_directory(self.root).files
        self.assertEqual(item.size, len(payload))
        self.assertEqual(item.sha256, sha(payload))

    def test_ignore_patterns_are_recorded_sorted_and_deduplicated(self) -> None:
        self.write("f", b"d")
        result = hash_directory(self.root, ignore_patterns=["*.pyc", "build", "*.pyc"])
        self.assertEqual(result.ignore_patterns, ("*.pyc", "build"))


class TestIgnorePatterns(TempTreeCase):
    def test_ignores_matching_file_basename(self) -> None:
        self.write("keep.py")
        self.write("pkg/mod.pyc")
        result = hash_directory(self.root, ignore_patterns=["*.pyc"])
        self.assertEqual([f.path for f in result.files], ["keep.py"])

    def test_prunes_matching_directory_component(self) -> None:
        self.write("src/a.py")
        self.write("build/out/b.py")
        self.write("pkg/build/c.py")
        result = hash_directory(self.root, ignore_patterns=["build"])
        self.assertEqual([f.path for f in result.files], ["src/a.py"])

    def test_full_relative_path_pattern(self) -> None:
        self.write("docs/a.md")
        self.write("other/a.md")
        result = hash_directory(self.root, ignore_patterns=["docs/*.md"])
        self.assertEqual([f.path for f in result.files], ["other/a.md"])

    def test_pattern_matches_nothing_keeps_everything(self) -> None:
        self.write("a")
        result = hash_directory(self.root, ignore_patterns=["zzz*"])
        self.assertEqual(len(result.files), 1)

    def test_ignored_tree_hash_equals_tree_without_ignored_files(self) -> None:
        self.write("a", b"1")
        base = hash_directory(self.root).tree_sha256
        self.write("tmp.log", b"noise")
        self.assertEqual(hash_directory(self.root, ignore_patterns=["*.log"]).tree_sha256, base)

    def test_rejects_bare_string_as_patterns(self) -> None:
        self.write("a")
        with self.assertRaises(ArtifactDigestError):
            hash_directory(self.root, ignore_patterns="*.pyc")

    def test_rejects_invalid_pattern(self) -> None:
        self.write("a")
        for pattern in ("", "  ", 7, "/abs"):
            with self.subTest(pattern=pattern):
                with self.assertRaises(ArtifactDigestError):
                    hash_directory(self.root, ignore_patterns=[pattern])  # type: ignore[list-item]


@unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
class TestSymlinkRejection(TempTreeCase):
    def _link(self, target: str, name: str) -> None:
        try:
            os.symlink(target, self.root / name)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"cannot create symlink: {exc}")

    def test_rejects_symlink_to_file(self) -> None:
        self.write("real")
        self._link("real", "link")
        with self.assertRaises(SymlinkRejectedError) as ctx:
            hash_directory(self.root)
        self.assertIn("link", str(ctx.exception))

    def test_rejects_symlink_to_directory_without_following(self) -> None:
        self.write("inner/f")
        self._link("inner", "dirlink")
        with self.assertRaises(SymlinkRejectedError):
            hash_directory(self.root)

    def test_rejects_dangling_symlink(self) -> None:
        self._link("missing", "dangling")
        with self.assertRaises(SymlinkRejectedError):
            hash_directory(self.root)

    def test_rejects_symlink_root(self) -> None:
        real = Path(self._tmp.name) / "real"
        real.mkdir()
        link = Path(self._tmp.name) / "rootlink"
        try:
            os.symlink(real, link)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"cannot create symlink: {exc}")
        with self.assertRaises(SymlinkRejectedError):
            hash_directory(link)

    def test_ignored_symlink_is_not_examined(self) -> None:
        self.write("a")
        self._link("a", "skipme.lnk")
        result = hash_directory(self.root, ignore_patterns=["*.lnk"])
        self.assertEqual([f.path for f in result.files], ["a"])


class TestHashDirectoryErrors(TempTreeCase):
    def test_rejects_missing_root(self) -> None:
        with self.assertRaises(ArtifactDigestError):
            hash_directory(self.root / "nope")

    def test_rejects_file_as_root(self) -> None:
        self.write("f")
        with self.assertRaises(ArtifactDigestError):
            hash_directory(self.root / "f")

    def test_rejects_empty_root_string(self) -> None:
        with self.assertRaises(ArtifactDigestError):
            hash_directory("")

    def test_rejects_non_path_root(self) -> None:
        for root in (None, 3, b"bytes-root"):
            with self.subTest(root=root):
                with self.assertRaises(ArtifactDigestError):
                    hash_directory(root)  # type: ignore[arg-type]

    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifo unsupported")
    def test_rejects_special_files(self) -> None:
        try:
            os.mkfifo(self.root / "pipe")
        except OSError as exc:
            self.skipTest(f"cannot create fifo: {exc}")
        with self.assertRaises(ArtifactDigestError) as ctx:
            hash_directory(self.root)
        self.assertIn("special file", str(ctx.exception))


class TestRenderManifest(TempTreeCase):
    def test_canonical_json_shape(self) -> None:
        self.write("b", b"bb")
        self.write("a", b"a")
        text = render_manifest(hash_directory(self.root, ignore_patterns=["*.tmp"]))
        self.assertTrue(text.endswith("\n"))
        data = json.loads(text)
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["algorithm"], "sha256")
        self.assertEqual(data["ignore_patterns"], ["*.tmp"])
        self.assertEqual([f["path"] for f in data["files"]], ["a", "b"])
        self.assertEqual(data["total_size"], 3)
        self.assertEqual(list(data), sorted(data))

    def test_render_is_byte_identical_for_same_tree(self) -> None:
        self.write("x/y", b"1")
        self.assertEqual(render_manifest(hash_directory(self.root)), render_manifest(hash_directory(self.root)))

    def test_round_trip(self) -> None:
        self.write("a/b", b"data")
        self.write("c", b"")
        digest = hash_directory(self.root, ignore_patterns=["skip"])
        self.assertEqual(parse_manifest(render_manifest(digest)), digest)

    def test_rejects_non_digest(self) -> None:
        with self.assertRaises(ArtifactDigestError):
            render_manifest({"files": []})  # type: ignore[arg-type]


class TestParseManifestErrors(unittest.TestCase):
    def _valid(self) -> dict:
        digest = DirectoryDigest(files=(FileDigest("a", 1, H),))
        return json.loads(render_manifest(digest))

    def _parse(self, data: object) -> DirectoryDigest:
        return parse_manifest(json.dumps(data))

    def test_valid_manifest_parses(self) -> None:
        self.assertEqual(self._parse(self._valid()).files[0].path, "a")

    def test_rejects_non_str_input(self) -> None:
        with self.assertRaises(ArtifactDigestError):
            parse_manifest(b"{}")  # type: ignore[arg-type]

    def test_rejects_invalid_json(self) -> None:
        with self.assertRaises(ArtifactDigestError) as ctx:
            parse_manifest("{not json")
        self.assertIn("not valid JSON", str(ctx.exception))

    def test_rejects_non_object_top_level(self) -> None:
        with self.assertRaises(ArtifactDigestError):
            parse_manifest("[]")

    def test_rejects_missing_key(self) -> None:
        data = self._valid()
        del data["tree_sha256"]
        with self.assertRaisesRegex(ArtifactDigestError, "missing key 'tree_sha256'"):
            self._parse(data)

    def test_rejects_wrong_version(self) -> None:
        data = self._valid()
        data["version"] = 2
        with self.assertRaisesRegex(ArtifactDigestError, "unsupported manifest version"):
            self._parse(data)

    def test_rejects_bool_version(self) -> None:
        data = self._valid()
        data["version"] = True
        with self.assertRaises(ArtifactDigestError):
            self._parse(data)

    def test_rejects_wrong_algorithm(self) -> None:
        data = self._valid()
        data["algorithm"] = "md5"
        with self.assertRaisesRegex(ArtifactDigestError, "unsupported algorithm"):
            self._parse(data)

    def test_rejects_files_not_list(self) -> None:
        data = self._valid()
        data["files"] = {}
        with self.assertRaises(ArtifactDigestError):
            self._parse(data)

    def test_rejects_non_object_file_record(self) -> None:
        data = self._valid()
        data["files"] = ["a"]
        with self.assertRaisesRegex(ArtifactDigestError, "file record 0"):
            self._parse(data)

    def test_rejects_file_record_missing_field(self) -> None:
        data = self._valid()
        del data["files"][0]["sha256"]
        with self.assertRaises(ArtifactDigestError):
            self._parse(data)

    def test_rejects_file_record_bad_types(self) -> None:
        data = self._valid()
        data["files"][0]["size"] = "1"
        with self.assertRaises(ArtifactDigestError):
            self._parse(data)

    def test_rejects_tampered_tree_hash(self) -> None:
        data = self._valid()
        data["tree_sha256"] = "b" * 64
        with self.assertRaisesRegex(ArtifactDigestError, "tree_sha256 does not match"):
            self._parse(data)

    def test_rejects_tampered_total_size(self) -> None:
        data = self._valid()
        data["total_size"] = 99
        with self.assertRaisesRegex(ArtifactDigestError, "total_size does not match"):
            self._parse(data)

    def test_rejects_unsorted_manifest_files(self) -> None:
        digest = DirectoryDigest(files=(FileDigest("a", 1, H), FileDigest("b", 1, H)))
        data = json.loads(render_manifest(digest))
        data["files"].reverse()
        with self.assertRaises(ArtifactDigestError):
            self._parse(data)

    def test_rejects_invalid_path_in_manifest(self) -> None:
        data = self._valid()
        data["files"][0]["path"] = "../escape"
        with self.assertRaises(ArtifactDigestError):
            self._parse(data)

    def test_rejects_bad_ignore_patterns_in_manifest(self) -> None:
        data = self._valid()
        data["ignore_patterns"] = [3]
        with self.assertRaises(ArtifactDigestError):
            self._parse(data)


if __name__ == "__main__":
    unittest.main()
