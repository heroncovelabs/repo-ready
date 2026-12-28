import hashlib
import json
import os
import socket
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready.d28a_artifact_digest_027 import (
    ArtifactDigestError,
    DirectoryDigest,
    FileDigest,
    digest_directory,
    normalize_ignore_patterns,
    parse_manifest,
    render_manifest,
)

H_EMPTY = hashlib.sha256(b"").hexdigest()
H_HI = hashlib.sha256(b"hi").hexdigest()
H_X = hashlib.sha256(b"x").hexdigest()


def write(root: Path, rel: str, data: bytes = b"") -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


class TempTree(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()


class TestHappyPath(TempTree):
    def test_hashes_regular_files_with_sizes(self) -> None:
        write(self.root, "a.txt", b"hi")
        write(self.root, "sub/b.bin", b"x")
        result = digest_directory(self.root)
        self.assertEqual(
            result.files,
            (
                FileDigest(path="a.txt", size=2, sha256=H_HI),
                FileDigest(path="sub/b.bin", size=1, sha256=H_X),
            ),
        )

    def test_empty_directory_has_no_files_and_stable_tree_digest(self) -> None:
        result = digest_directory(self.root)
        self.assertEqual(result.files, ())
        self.assertEqual(result, digest_directory(self.root))
        self.assertEqual(len(result.tree_sha256), 64)

    def test_empty_file_is_hashed(self) -> None:
        write(self.root, "empty")
        result = digest_directory(self.root)
        self.assertEqual(result.files, (FileDigest("empty", 0, H_EMPTY),))

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"ab" * (1 << 17)
        write(self.root, "big", data)
        result = digest_directory(self.root)
        self.assertEqual(result.files[0].size, len(data))
        self.assertEqual(result.files[0].sha256, hashlib.sha256(data).hexdigest())

    def test_accepts_str_and_pathlike_roots(self) -> None:
        write(self.root, "f", b"hi")
        self.assertEqual(digest_directory(str(self.root)), digest_directory(self.root))

    def test_tree_digest_is_independent_of_creation_order(self) -> None:
        other = Path(self.root.parent) / "other"
        write(self.root, "a", b"1")
        write(self.root, "b", b"2")
        write(other, "b", b"2")
        write(other, "a", b"1")
        self.assertEqual(digest_directory(self.root), digest_directory(other))

    def test_tree_digest_changes_when_content_changes(self) -> None:
        write(self.root, "f", b"hi")
        before = digest_directory(self.root).tree_sha256
        write(self.root, "f", b"ho")
        self.assertNotEqual(before, digest_directory(self.root).tree_sha256)

    def test_tree_digest_changes_when_name_changes_with_same_content(self) -> None:
        write(self.root, "one", b"same")
        before = digest_directory(self.root).tree_sha256
        (self.root / "one").rename(self.root / "two")
        self.assertNotEqual(before, digest_directory(self.root).tree_sha256)

    def test_files_are_sorted_by_codepoint_path(self) -> None:
        for name in ["b", "B", "a/z", "a-b", "a/a"]:
            write(self.root, name, b"")
        paths = [f.path for f in digest_directory(self.root).files]
        self.assertEqual(paths, ["B", "a-b", "a/a", "a/z", "b"])

    def test_dotfiles_are_included_by_default(self) -> None:
        write(self.root, ".env", b"x")
        self.assertEqual([f.path for f in digest_directory(self.root).files], [".env"])


class TestIgnorePatterns(TempTree):
    def test_component_glob_excludes_matching_files_anywhere(self) -> None:
        write(self.root, "keep.py", b"hi")
        write(self.root, "pkg/mod.pyc", b"x")
        write(self.root, "pkg/deep/other.pyc", b"x")
        result = digest_directory(self.root, ["*.pyc"])
        self.assertEqual([f.path for f in result.files], ["keep.py"])

    def test_directory_pattern_skips_whole_subtree(self) -> None:
        write(self.root, "node_modules/a/b/c", b"x")
        write(self.root, "src/main.py", b"hi")
        result = digest_directory(self.root, ["node_modules"])
        self.assertEqual([f.path for f in result.files], ["src/main.py"])

    def test_relative_path_pattern_matches_full_path_only(self) -> None:
        write(self.root, "build/out.txt", b"x")
        write(self.root, "src/build/out.txt", b"x")
        result = digest_directory(self.root, ["build/out.txt"])
        self.assertEqual([f.path for f in result.files], ["src/build/out.txt"])

    def test_ignore_matching_is_case_sensitive(self) -> None:
        write(self.root, "README.md", b"x")
        self.assertEqual(len(digest_directory(self.root, ["readme.md"]).files), 1)

    def test_ignored_entries_do_not_affect_tree_digest(self) -> None:
        other = Path(self.root.parent) / "other"
        write(self.root, "a", b"1")
        write(self.root, "cache.tmp", b"noise")
        write(other, "a", b"1")
        self.assertEqual(
            digest_directory(self.root, ["*.tmp"]), digest_directory(other)
        )

    def test_ignored_symlink_is_not_rejected(self) -> None:
        write(self.root, "real", b"x")
        os.symlink(self.root / "real", self.root / "skip.lnk")
        result = digest_directory(self.root, ["*.lnk"])
        self.assertEqual([f.path for f in result.files], ["real"])

    def test_none_and_empty_ignore_are_equivalent(self) -> None:
        write(self.root, "a", b"x")
        self.assertEqual(digest_directory(self.root, None), digest_directory(self.root, []))

    def test_normalize_sorts_and_dedupes(self) -> None:
        self.assertEqual(normalize_ignore_patterns(["b", "a", "b"]), ("a", "b"))
        self.assertEqual(normalize_ignore_patterns(None), ())

    def test_rejects_string_instead_of_iterable(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "not a string"):
            normalize_ignore_patterns("*.pyc")

    def test_rejects_non_string_pattern(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "must be a string, got int"):
            normalize_ignore_patterns([1])  # type: ignore[list-item]

    def test_rejects_empty_and_blank_pattern(self) -> None:
        for bad in ["", "   "]:
            with self.subTest(pattern=bad):
                with self.assertRaisesRegex(ArtifactDigestError, "empty or blank"):
                    normalize_ignore_patterns([bad])

    def test_rejects_nul_in_pattern(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "NUL"):
            normalize_ignore_patterns(["a\x00b"])


@unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
class TestSymlinkRejection(TempTree):
    def test_file_symlink_is_rejected(self) -> None:
        write(self.root, "real", b"x")
        os.symlink(self.root / "real", self.root / "link")
        with self.assertRaisesRegex(ArtifactDigestError, "symlink 'link' is rejected"):
            digest_directory(self.root)

    def test_directory_symlink_is_rejected_not_followed(self) -> None:
        outside = Path(self.root.parent) / "outside"
        write(outside, "secret", b"x")
        os.symlink(outside, self.root / "linkdir")
        with self.assertRaisesRegex(ArtifactDigestError, "symlink 'linkdir' is rejected"):
            digest_directory(self.root)

    def test_dangling_symlink_is_rejected(self) -> None:
        os.symlink(self.root / "missing", self.root / "dangling")
        with self.assertRaisesRegex(ArtifactDigestError, "symlink 'dangling'"):
            digest_directory(self.root)

    def test_symlinked_root_is_rejected(self) -> None:
        link = Path(self.root.parent) / "rootlink"
        os.symlink(self.root, link)
        with self.assertRaisesRegex(ArtifactDigestError, "root .* is a symlink"):
            digest_directory(link)

    def test_nested_symlink_is_rejected(self) -> None:
        write(self.root, "a/b/c", b"x")
        os.symlink(self.root / "a", self.root / "a/b/loop")
        with self.assertRaisesRegex(ArtifactDigestError, "symlink 'a/b/loop'"):
            digest_directory(self.root)


@unittest.skipUnless(hasattr(socket, "AF_UNIX"), "unix sockets unsupported")
class TestSpecialFiles(TempTree):
    def test_unix_socket_is_rejected(self) -> None:
        sock_path = self.root / "s.sock"
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(str(sock_path))
            with self.assertRaisesRegex(ArtifactDigestError, "special file 's.sock'"):
                digest_directory(self.root)
        finally:
            server.close()


class TestInvalidRoots(TempTree):
    def test_missing_root(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "cannot be read"):
            digest_directory(self.root / "nope")

    def test_root_is_regular_file(self) -> None:
        write(self.root, "f", b"x")
        with self.assertRaisesRegex(ArtifactDigestError, "is not a directory"):
            digest_directory(self.root / "f")

    def test_empty_string_root(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "non-empty path"):
            digest_directory("")

    def test_nul_in_root(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "without NUL"):
            digest_directory("a\x00b")

    def test_non_path_root(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "must be a path, got int"):
            digest_directory(3)  # type: ignore[arg-type]

    @unittest.skipIf(os.name != "posix" or os.geteuid() == 0, "needs non-root POSIX")
    def test_unreadable_subdirectory_is_reported(self) -> None:
        write(self.root, "locked/f", b"x")
        (self.root / "locked").chmod(0)
        try:
            with self.assertRaisesRegex(ArtifactDigestError, "cannot list directory 'locked'"):
                digest_directory(self.root)
        finally:
            (self.root / "locked").chmod(0o755)


class TestTypedRecords(unittest.TestCase):
    def test_file_digest_is_frozen(self) -> None:
        entry = FileDigest("a", 0, H_EMPTY)
        with self.assertRaises(FrozenInstanceError):
            entry.size = 1  # type: ignore[misc]

    def test_file_digest_rejects_bad_paths(self) -> None:
        for bad in ["", "/abs", "a/../b", "a//b", "./a", "a\\b", "a/./b", "a\x00"]:
            with self.subTest(path=bad):
                with self.assertRaises(ArtifactDigestError):
                    FileDigest(bad, 0, H_EMPTY)

    def test_file_digest_rejects_bad_size(self) -> None:
        for bad in [-1, True, 1.0, "1"]:
            with self.subTest(size=bad):
                with self.assertRaisesRegex(ArtifactDigestError, "size"):
                    FileDigest("a", bad, H_EMPTY)  # type: ignore[arg-type]

    def test_file_digest_rejects_bad_hash(self) -> None:
        for bad in ["", "ABC", H_EMPTY.upper(), H_EMPTY[:-1], "g" * 64]:
            with self.subTest(sha=bad):
                with self.assertRaisesRegex(ArtifactDigestError, "sha256"):
                    FileDigest("a", 0, bad)

    def test_directory_digest_rejects_unsorted_or_duplicate_files(self) -> None:
        a = FileDigest("a", 0, H_EMPTY)
        b = FileDigest("b", 0, H_EMPTY)
        tree = DirectoryDigest(files=(a, b), tree_sha256=_tree_of((a, b)))
        self.assertEqual(tree.files, (a, b))
        with self.assertRaisesRegex(ArtifactDigestError, "unique and sorted"):
            DirectoryDigest(files=(b, a), tree_sha256=_tree_of((b, a)))
        with self.assertRaisesRegex(ArtifactDigestError, "unique and sorted"):
            DirectoryDigest(files=(a, a), tree_sha256=_tree_of((a, a)))

    def test_directory_digest_rejects_wrong_tree_digest(self) -> None:
        a = FileDigest("a", 0, H_EMPTY)
        with self.assertRaisesRegex(ArtifactDigestError, "does not match"):
            DirectoryDigest(files=(a,), tree_sha256=H_EMPTY)

    def test_directory_digest_rejects_list_instead_of_tuple(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "tuple of FileDigest"):
            DirectoryDigest(files=[], tree_sha256=_tree_of(()))  # type: ignore[arg-type]


def _tree_of(files: tuple[FileDigest, ...]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.path}\x00{f.size}\x00{f.sha256}\n".encode("utf-8"))
    return h.hexdigest()


class TestManifest(TempTree):
    def test_round_trip(self) -> None:
        write(self.root, "a", b"hi")
        write(self.root, "d/e", b"x")
        digest = digest_directory(self.root)
        self.assertEqual(parse_manifest(render_manifest(digest)), digest)

    def test_render_is_canonical_and_deterministic(self) -> None:
        write(self.root, "a", b"hi")
        text = render_manifest(digest_directory(self.root))
        self.assertTrue(text.endswith("\n"))
        data = json.loads(text)
        self.assertEqual(list(data), ["algorithm", "files", "tree_sha256", "version"])
        self.assertEqual(data["files"], [{"path": "a", "sha256": H_HI, "size": 2}])
        self.assertEqual(text, render_manifest(digest_directory(self.root)))

    def test_render_empty_tree(self) -> None:
        data = json.loads(render_manifest(digest_directory(self.root)))
        self.assertEqual(data["files"], [])

    def test_render_rejects_non_digest(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "expects a DirectoryDigest"):
            render_manifest({"files": []})  # type: ignore[arg-type]

    def test_parse_rejects_invalid_json(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "not valid JSON"):
            parse_manifest("{nope")

    def test_parse_rejects_non_string_and_non_object(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "must be a string"):
            parse_manifest(b"{}")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ArtifactDigestError, "must be a JSON object"):
            parse_manifest("[]")

    def test_parse_rejects_wrong_keys(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "manifest keys"):
            parse_manifest(json.dumps({"version": 1}))

    def test_parse_rejects_unsupported_version_and_algorithm(self) -> None:
        base = json.loads(render_manifest(digest_directory(self.root)))
        for key, value in [("version", 2), ("version", True), ("algorithm", "md5")]:
            with self.subTest(key=key, value=value):
                doc = dict(base, **{key: value})
                with self.assertRaisesRegex(ArtifactDigestError, "unsupported"):
                    parse_manifest(json.dumps(doc))

    def test_parse_rejects_non_list_files(self) -> None:
        base = json.loads(render_manifest(digest_directory(self.root)))
        base["files"] = {}
        with self.assertRaisesRegex(ArtifactDigestError, "must be a list"):
            parse_manifest(json.dumps(base))

    def test_parse_rejects_malformed_records(self) -> None:
        write(self.root, "a", b"hi")
        base = json.loads(render_manifest(digest_directory(self.root)))
        bad_records = [
            "not-an-object",
            {"path": "a", "size": 2},
            {"path": "a", "size": 2, "sha256": H_HI, "extra": 1},
            {"path": "../a", "size": 2, "sha256": H_HI},
            {"path": "a", "size": -2, "sha256": H_HI},
            {"path": "a", "size": 2, "sha256": "zz"},
        ]
        for record in bad_records:
            with self.subTest(record=record):
                doc = dict(base, files=[record])
                with self.assertRaises(ArtifactDigestError):
                    parse_manifest(json.dumps(doc))

    def test_parse_rejects_tampered_tree_digest(self) -> None:
        write(self.root, "a", b"hi")
        base = json.loads(render_manifest(digest_directory(self.root)))
        base["files"][0]["size"] = 3
        with self.assertRaisesRegex(ArtifactDigestError, "does not match"):
            parse_manifest(json.dumps(base))

    def test_parse_rejects_unsorted_records(self) -> None:
        write(self.root, "a", b"hi")
        write(self.root, "b", b"x")
        base = json.loads(render_manifest(digest_directory(self.root)))
        base["files"].reverse()
        with self.assertRaisesRegex(ArtifactDigestError, "unique and sorted"):
            parse_manifest(json.dumps(base))


if __name__ == "__main__":
    unittest.main()
