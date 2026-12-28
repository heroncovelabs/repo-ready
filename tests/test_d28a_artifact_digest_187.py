import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready.d28a_artifact_digest_187 import (
    ArtifactDigestError,
    FileDigest,
    SymlinkError,
    TreeDigest,
    build_manifest,
    digest_tree,
    manifest_json,
    parse_manifest,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(root: Path, rel: str, data: bytes = b"x") -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()


class TestFileDigestValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = FileDigest(path="a/b.txt", size=0, sha256=SHA_A)
        self.assertEqual(record.path, "a/b.txt")

    def test_is_frozen(self) -> None:
        record = FileDigest(path="a", size=1, sha256=SHA_A)
        with self.assertRaises(FrozenInstanceError):
            record.size = 2  # type: ignore[misc]

    def test_rejects_bad_paths(self) -> None:
        for bad in ("", "/abs", "../up", "a/../b", "a//b", "./a", "a/", "a\\b", "a\x00b", 3):
            with self.subTest(path=bad), self.assertRaises(ArtifactDigestError):
                FileDigest(path=bad, size=1, sha256=SHA_A)  # type: ignore[arg-type]

    def test_rejects_bad_size(self) -> None:
        for bad in (-1, True, 1.5, "1"):
            with self.subTest(size=bad), self.assertRaises(ArtifactDigestError):
                FileDigest(path="a", size=bad, sha256=SHA_A)  # type: ignore[arg-type]

    def test_rejects_bad_sha(self) -> None:
        for bad in ("", "A" * 64, "a" * 63, "g" * 64, None):
            with self.subTest(sha=bad), self.assertRaises(ArtifactDigestError):
                FileDigest(path="a", size=1, sha256=bad)  # type: ignore[arg-type]

    def test_size_zero_boundary_accepted(self) -> None:
        self.assertEqual(FileDigest(path="a", size=0, sha256=SHA_A).size, 0)


class TestDigestTreeHappyPath(TempTreeCase):
    def test_empty_directory(self) -> None:
        tree = digest_tree(self.root)
        self.assertEqual(tree.files, ())
        self.assertEqual(tree.total_size, 0)
        self.assertEqual(tree.tree_sha256, sha(b""))

    def test_single_file_digest(self) -> None:
        write(self.root, "f.txt", b"hello")
        tree = digest_tree(self.root)
        self.assertEqual(tree.files, (FileDigest(path="f.txt", size=5, sha256=sha(b"hello")),))
        self.assertEqual(tree.total_size, 5)
        self.assertEqual(tree.tree_sha256, sha(f"f.txt\x005\x00{sha(b'hello')}\n".encode()))

    def test_nested_files_sorted_by_posix_path(self) -> None:
        write(self.root, "z.txt", b"z")
        write(self.root, "a/b/c.txt", b"c")
        write(self.root, "a/a.txt", b"a")
        write(self.root, "A.txt", b"upper")
        paths = [f.path for f in digest_tree(self.root).files]
        self.assertEqual(paths, ["A.txt", "a/a.txt", "a/b/c.txt", "z.txt"])

    def test_deterministic_across_creation_order(self) -> None:
        other = Path(self._tmp.name) / "other"
        other.mkdir()
        write(self.root, "x/1", b"1")
        write(self.root, "y", b"2")
        write(other, "y", b"2")
        write(other, "x/1", b"1")
        self.assertEqual(digest_tree(self.root), digest_tree(other))

    def test_content_change_changes_tree_digest(self) -> None:
        write(self.root, "f", b"one")
        before = digest_tree(self.root).tree_sha256
        write(self.root, "f", b"two")
        self.assertNotEqual(before, digest_tree(self.root).tree_sha256)

    def test_rename_changes_tree_digest(self) -> None:
        write(self.root, "f", b"same")
        before = digest_tree(self.root).tree_sha256
        (self.root / "f").rename(self.root / "g")
        self.assertNotEqual(before, digest_tree(self.root).tree_sha256)

    def test_empty_file_and_large_file(self) -> None:
        write(self.root, "empty", b"")
        big = os.urandom(3 * (1 << 16) + 7)
        write(self.root, "big", big)
        files = {f.path: f for f in digest_tree(self.root).files}
        self.assertEqual(files["empty"], FileDigest("empty", 0, sha(b"")))
        self.assertEqual(files["big"], FileDigest("big", len(big), sha(big)))

    def test_accepts_pathlike_and_str(self) -> None:
        write(self.root, "f", b"q")
        self.assertEqual(digest_tree(str(self.root)), digest_tree(self.root))

    def test_returns_typed_tree(self) -> None:
        write(self.root, "f", b"q")
        tree = digest_tree(self.root)
        self.assertIsInstance(tree, TreeDigest)
        self.assertIsInstance(tree.files, tuple)


class TestIgnorePatterns(TempTreeCase):
    def setUp(self) -> None:
        super().setUp()
        write(self.root, "keep.py", b"k")
        write(self.root, "debug.log", b"d")
        write(self.root, "build/out.bin", b"o")
        write(self.root, "src/mod.log", b"m")
        write(self.root, "src/mod.py", b"p")

    def paths(self, ignore: tuple[str, ...] = ()) -> list[str]:
        return [f.path for f in digest_tree(self.root, ignore=ignore).files]

    def test_no_patterns_includes_everything(self) -> None:
        self.assertEqual(
            self.paths(), ["build/out.bin", "debug.log", "keep.py", "src/mod.log", "src/mod.py"]
        )

    def test_basename_glob(self) -> None:
        self.assertEqual(self.paths(("*.log",)), ["build/out.bin", "keep.py", "src/mod.py"])

    def test_directory_pruned(self) -> None:
        self.assertEqual(self.paths(("build",)), ["debug.log", "keep.py", "src/mod.log", "src/mod.py"])

    def test_relative_path_pattern(self) -> None:
        self.assertEqual(self.paths(("src/*.py",)), ["build/out.bin", "debug.log", "keep.py", "src/mod.log"])

    def test_ignored_tree_changes_do_not_affect_digest(self) -> None:
        before = digest_tree(self.root, ignore=("build",)).tree_sha256
        write(self.root, "build/out.bin", b"changed")
        write(self.root, "build/new.bin", b"new")
        self.assertEqual(before, digest_tree(self.root, ignore=("build",)).tree_sha256)

    def test_ignore_accepts_generator_and_list(self) -> None:
        self.assertEqual(self.paths(tuple(p for p in ["*.log"])), self.paths(("*.log",)))
        self.assertEqual(digest_tree(self.root, ignore=["*.log"]), digest_tree(self.root, ignore=("*.log",)))

    def test_pattern_matching_nothing_is_noop(self) -> None:
        self.assertEqual(self.paths(("nomatch*",)), self.paths())

    def test_invalid_patterns_raise(self) -> None:
        for bad in ("", "   ", "a\x00b", 5, None):
            with self.subTest(pattern=bad), self.assertRaises(ArtifactDigestError):
                digest_tree(self.root, ignore=(bad,))  # type: ignore[arg-type]

    def test_ignore_as_bare_string_rejected(self) -> None:
        with self.assertRaises(ArtifactDigestError):
            digest_tree(self.root, ignore="*.log")  # type: ignore[arg-type]


class TestSymlinkRejection(TempTreeCase):
    def setUp(self) -> None:
        super().setUp()
        try:
            os.symlink(os.devnull, self.root / "probe-link")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported on this platform")
        (self.root / "probe-link").unlink()

    def test_file_symlink_rejected(self) -> None:
        write(self.root, "real.txt", b"r")
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        with self.assertRaisesRegex(SymlinkError, "link.txt"):
            digest_tree(self.root)

    def test_directory_symlink_rejected(self) -> None:
        write(self.root, "real/f", b"r")
        os.symlink(self.root / "real", self.root / "alias", target_is_directory=True)
        with self.assertRaisesRegex(SymlinkError, "alias"):
            digest_tree(self.root)

    def test_dangling_symlink_rejected(self) -> None:
        os.symlink(self.root / "missing", self.root / "dangling")
        with self.assertRaises(SymlinkError):
            digest_tree(self.root)

    def test_symlink_root_rejected(self) -> None:
        write(self.root, "f", b"r")
        link = Path(self._tmp.name) / "linkroot"
        os.symlink(self.root, link, target_is_directory=True)
        with self.assertRaises(SymlinkError):
            digest_tree(link)

    def test_ignored_symlink_is_skipped(self) -> None:
        write(self.root, "f", b"r")
        os.symlink(self.root / "f", self.root / "skip.lnk")
        tree = digest_tree(self.root, ignore=("*.lnk",))
        self.assertEqual([f.path for f in tree.files], ["f"])

    def test_symlink_error_is_artifact_error(self) -> None:
        self.assertTrue(issubclass(SymlinkError, ArtifactDigestError))


class TestInvalidRoots(TempTreeCase):
    def test_missing_root(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "not an existing directory"):
            digest_tree(self.root / "nope")

    def test_file_as_root(self) -> None:
        write(self.root, "f", b"x")
        with self.assertRaises(ArtifactDigestError):
            digest_tree(self.root / "f")

    def test_non_path_root(self) -> None:
        for bad in (None, 3, b"bytes"):
            with self.subTest(root=bad), self.assertRaises(ArtifactDigestError):
                digest_tree(bad)  # type: ignore[arg-type]

    def test_error_messages_name_only_base_name(self) -> None:
        with self.assertRaises(ArtifactDigestError) as ctx:
            digest_tree(self.root / "missing-dir")
        self.assertIn("missing-dir", str(ctx.exception))
        self.assertNotIn(str(self.root), str(ctx.exception))


class TestManifest(TempTreeCase):
    def make_tree(self) -> TreeDigest:
        write(self.root, "b.txt", b"bee")
        write(self.root, "a/c.txt", b"")
        return digest_tree(self.root)

    def test_build_manifest_shape(self) -> None:
        tree = self.make_tree()
        manifest = build_manifest(tree)
        self.assertEqual(manifest["version"], 1)
        self.assertEqual(manifest["tree_sha256"], tree.tree_sha256)
        self.assertEqual(
            manifest["files"],
            [
                {"path": "a/c.txt", "size": 0, "sha256": sha(b"")},
                {"path": "b.txt", "size": 3, "sha256": sha(b"bee")},
            ],
        )

    def test_manifest_json_is_deterministic_and_sorted(self) -> None:
        tree = self.make_tree()
        text = manifest_json(tree)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(text, manifest_json(digest_tree(self.root)))
        self.assertEqual(json.loads(text), build_manifest(tree))
        self.assertEqual(text, json.dumps(build_manifest(tree), indent=2, sort_keys=True) + "\n")

    def test_round_trip(self) -> None:
        tree = self.make_tree()
        self.assertEqual(parse_manifest(manifest_json(tree)), tree)

    def test_round_trip_empty_tree(self) -> None:
        tree = digest_tree(self.root)
        self.assertEqual(parse_manifest(manifest_json(tree)), tree)

    def test_build_manifest_rejects_non_tree(self) -> None:
        with self.assertRaises(ArtifactDigestError):
            build_manifest({"files": []})  # type: ignore[arg-type]

    def test_parse_rejects_invalid_json_and_shapes(self) -> None:
        good = json.loads(manifest_json(self.make_tree()))
        cases = {
            "not json": "{",
            "not object": "[]",
            "bad version": json.dumps({**good, "version": 2}),
            "files not list": json.dumps({**good, "files": {}}),
            "extra key": json.dumps({**good, "files": [{**good["files"][0], "mode": 1}]}),
            "missing key": json.dumps({**good, "files": [{"path": "a", "size": 1}]}),
            "bad record size": json.dumps(
                {**good, "files": [{"path": "a", "size": -1, "sha256": SHA_A}]}
            ),
            "bad record sha": json.dumps({**good, "files": [{"path": "a", "size": 1, "sha256": "zz"}]}),
            "non-dict record": json.dumps({**good, "files": ["a"]}),
        }
        for label, text in cases.items():
            with self.subTest(case=label), self.assertRaises(ArtifactDigestError):
                parse_manifest(text)

    def test_parse_rejects_unsorted_or_duplicate_records(self) -> None:
        rec_a = {"path": "a", "size": 1, "sha256": SHA_A}
        rec_b = {"path": "b", "size": 1, "sha256": SHA_B}
        for records in ([rec_b, rec_a], [rec_a, rec_a]):
            files = [dict(r) for r in records]
            tree_sha = sha(
                "".join(f"{r['path']}\x00{r['size']}\x00{r['sha256']}\n" for r in records).encode()
            )
            text = json.dumps({"version": 1, "tree_sha256": tree_sha, "files": files})
            with self.subTest(records=[r["path"] for r in records]), self.assertRaises(ArtifactDigestError):
                parse_manifest(text)

    def test_parse_rejects_tampered_tree_digest(self) -> None:
        good = json.loads(manifest_json(self.make_tree()))
        good["tree_sha256"] = "0" * 64
        with self.assertRaisesRegex(ArtifactDigestError, "tree_sha256"):
            parse_manifest(json.dumps(good))

    def test_parse_rejects_non_string(self) -> None:
        with self.assertRaises(ArtifactDigestError):
            parse_manifest(b"{}")  # type: ignore[arg-type]

    def test_parse_rejects_bad_path_in_record(self) -> None:
        good = json.loads(manifest_json(self.make_tree()))
        good["files"][0]["path"] = "../escape"
        with self.assertRaises(ArtifactDigestError):
            parse_manifest(json.dumps(good))


if __name__ == "__main__":
    unittest.main()
