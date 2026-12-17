import dataclasses
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.fixture_guard import (
    FixtureDrift,
    FixtureManifest,
    build_fixture_manifest,
    verify_fixture_manifest,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FixtureGuardTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "repo"
        self.root.mkdir()
        self.outside = Path(tmp.name).resolve() / "outside"
        self.outside.mkdir()

    def write(self, rel: str, data: bytes) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class TestBuild(FixtureGuardTestCase):
    def test_directory_and_file_roots_are_digested(self) -> None:
        self.write("tests/fixtures/b.json", b"{}")
        self.write("tests/fixtures/nested/a.txt", b"a\n")
        self.write("tests/golden.txt", b"gold")
        self.write("src/ignored.py", b"x")
        manifest = build_fixture_manifest(self.root, ["tests/golden.txt", "tests/fixtures"])
        self.assertEqual(manifest.roots, ("tests/fixtures", "tests/golden.txt"))
        self.assertEqual(
            manifest.files,
            (
                ("tests/fixtures/b.json", sha(b"{}")),
                ("tests/fixtures/nested/a.txt", sha(b"a\n")),
                ("tests/golden.txt", sha(b"gold")),
            ),
        )

    def test_deterministic_and_normalized(self) -> None:
        self.write("tests/fixtures/a.bin", b"\x00\x01")
        self.write("tests/fixtures/b.bin", b"")
        first = build_fixture_manifest(self.root, ["tests/fixtures"])
        second = build_fixture_manifest(
            str(self.root), ("tests\\fixtures", "./tests/fixtures/", "tests/fixtures/a.bin")
        )
        self.assertEqual(first, build_fixture_manifest(self.root, ["tests/fixtures"]))
        self.assertEqual(first.roots, ("tests/fixtures",))
        self.assertEqual(second.roots, ("tests/fixtures", "tests/fixtures/a.bin"))
        self.assertEqual(first.files, second.files)
        self.assertEqual(first.digests["tests/fixtures/b.bin"], sha(b""))

    def test_empty_paths_and_missing_paths_yield_empty_manifest(self) -> None:
        self.assertEqual(build_fixture_manifest(self.root, []), FixtureManifest(roots=()))
        manifest = build_fixture_manifest(self.root, ["tests/missing"])
        self.assertEqual(manifest.roots, ("tests/missing",))
        self.assertEqual(manifest.files, ())

    def test_empty_directory_has_no_files(self) -> None:
        (self.root / "tests" / "fixtures").mkdir(parents=True)
        self.assertEqual(build_fixture_manifest(self.root, ["tests/fixtures"]).files, ())

    def test_symlinks_are_digested_not_followed(self) -> None:
        secret = self.outside / "secret.txt"
        secret.write_bytes(b"top secret")
        (self.root / "fx").mkdir()
        os.symlink(secret, self.root / "fx" / "leak")
        os.symlink(self.outside, self.root / "fx" / "outdir")
        manifest = build_fixture_manifest(self.root, ["fx"])
        self.assertEqual(
            manifest.files,
            (
                ("fx/leak", sha(b"symlink\0" + os.fsencode(str(secret)))),
                ("fx/outdir", sha(b"symlink\0" + os.fsencode(str(self.outside)))),
            ),
        )
        self.assertNotIn(sha(b"top secret"), manifest.digests.values())

    def test_invalid_paths_are_rejected(self) -> None:
        for bad in ("/etc/passwd", "../outside", "tests/../../x", "", ".", "C:\\x"):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                build_fixture_manifest(self.root, [bad])

    def test_non_sequence_or_non_string_paths_are_rejected(self) -> None:
        for bad in ("tests/fixtures", b"tests", None, 3, [None], [b"x"]):
            with self.subTest(paths=bad), self.assertRaises(ValueError):
                build_fixture_manifest(self.root, bad)  # type: ignore[arg-type]

    def test_path_through_escaping_symlink_is_rejected(self) -> None:
        (self.outside / "data.txt").write_bytes(b"x")
        os.symlink(self.outside, self.root / "link")
        with self.assertRaisesRegex(ValueError, "escapes"):
            build_fixture_manifest(self.root, ["link/data.txt"])

    def test_missing_repository_root_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_fixture_manifest(self.root / "nope", ["tests"])


class TestVerify(FixtureGuardTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("tests/fixtures/keep.txt", b"keep")
        self.write("tests/fixtures/edit.txt", b"before")
        self.write("tests/fixtures/gone.txt", b"gone")
        self.manifest = build_fixture_manifest(self.root, ["tests/fixtures", "tests/later.txt"])

    def test_unchanged_tree_is_clean(self) -> None:
        drift = verify_fixture_manifest(self.root, self.manifest)
        self.assertEqual(drift, FixtureDrift())
        self.assertTrue(drift.clean)

    def test_added_modified_and_deleted_are_reported(self) -> None:
        self.write("tests/fixtures/edit.txt", b"after")
        (self.root / "tests/fixtures/gone.txt").unlink()
        self.write("tests/fixtures/sub/new.txt", b"new")
        self.write("tests/later.txt", b"late")
        self.write("tests/unrelated.txt", b"ignored")
        drift = verify_fixture_manifest(self.root, self.manifest)
        self.assertEqual(
            drift,
            FixtureDrift(
                added=("tests/fixtures/sub/new.txt", "tests/later.txt"),
                modified=("tests/fixtures/edit.txt",),
                deleted=("tests/fixtures/gone.txt",),
            ),
        )
        self.assertFalse(drift.clean)
        self.assertEqual(drift, verify_fixture_manifest(self.root, self.manifest))

    def test_whole_root_deleted(self) -> None:
        for name in ("keep.txt", "edit.txt", "gone.txt"):
            (self.root / "tests/fixtures" / name).unlink()
        (self.root / "tests/fixtures").rmdir()
        drift = verify_fixture_manifest(self.root, self.manifest)
        self.assertEqual(
            drift.deleted,
            ("tests/fixtures/edit.txt", "tests/fixtures/gone.txt", "tests/fixtures/keep.txt"),
        )
        self.assertEqual((drift.added, drift.modified), ((), ()))

    def test_file_replaced_by_symlink_is_modified(self) -> None:
        target = self.root / "tests/fixtures/keep.txt"
        target.unlink()
        os.symlink("edit.txt", target)
        drift = verify_fixture_manifest(self.root, self.manifest)
        self.assertEqual(drift.modified, ("tests/fixtures/keep.txt",))

    def test_accepts_serialized_manifest(self) -> None:
        data = json.loads(json.dumps(self.manifest.to_dict()))
        self.assertEqual(FixtureManifest.from_dict(data), self.manifest)
        self.write("tests/fixtures/edit.txt", b"after")
        drift = verify_fixture_manifest(self.root, data)
        self.assertEqual(drift.modified, ("tests/fixtures/edit.txt",))


class TestManifestValidation(unittest.TestCase):
    def test_manifest_is_frozen(self) -> None:
        manifest = FixtureManifest(roots=("a",))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            manifest.roots = ("b",)  # type: ignore[misc]

    def test_entries_are_sorted_and_normalized(self) -> None:
        digest = "0" * 64
        manifest = FixtureManifest(
            roots=("fx", "fx/"), files=(("fx/b", digest), ("fx\\a", digest))
        )
        self.assertEqual(manifest.roots, ("fx",))
        self.assertEqual(manifest.files, (("fx/a", digest), ("fx/b", digest)))

    def test_malformed_manifests_are_rejected(self) -> None:
        good = "a" * 64
        cases = [
            {"roots": ("fx",), "files": (("fx/a", "A" * 64),)},
            {"roots": ("fx",), "files": (("fx/a", "abc"),)},
            {"roots": ("fx",), "files": (("fx/a", None),)},
            {"roots": ("fx",), "files": (("other/a", good),)},
            {"roots": ("fx",), "files": (("fx/a", good), ("fx\\a", good))},
            {"roots": ("fx",), "files": (("fx/a",),)},
            {"roots": ("fx",), "files": ("fx/a",)},
            {"roots": ("../fx",), "files": ()},
            {"roots": "fx", "files": ()},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FixtureManifest(**kwargs)  # type: ignore[arg-type]

    def test_malformed_dicts_are_rejected(self) -> None:
        cases = [
            None,
            [],
            {},
            {"version": 2, "roots": [], "files": {}},
            {"version": 1, "roots": "fx", "files": {}},
            {"version": 1, "roots": [], "files": []},
            {"version": 1, "roots": ["fx"], "files": {"fx/a": 1}},
        ]
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                FixtureManifest.from_dict(data)  # type: ignore[arg-type]

    def test_verify_rejects_malformed_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            verify_fixture_manifest(Path(tmp), {"version": 1})


if __name__ == "__main__":
    unittest.main()
