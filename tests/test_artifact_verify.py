import dataclasses
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from repo_ready.artifact_verify import (
    EntryDifference,
    TarDiff,
    TarVerifyError,
    compare_reproducible_tars,
)

Spec = dict  # member attributes understood by ArtifactTestCase.write_tar


class ArtifactTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_tar(self, filename: str, members: list[Spec], mode: str = "w") -> Path:
        path = self.root / filename
        with tarfile.open(path, mode) as archive:
            for spec in members:
                info = tarfile.TarInfo(spec["name"])
                info.type = spec.get("type", tarfile.REGTYPE)
                info.mode = spec.get("mode", 0o644)
                info.uid = spec.get("uid", 0)
                info.gid = spec.get("gid", 0)
                info.mtime = spec.get("mtime", 0)
                info.linkname = spec.get("linkname", "")
                data = spec.get("data", b"")
                if info.type == tarfile.REGTYPE:
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
                else:
                    archive.addfile(info)
        return path

    def base_members(self) -> list[Spec]:
        return [
            {"name": "pkg", "type": tarfile.DIRTYPE, "mode": 0o755},
            {"name": "pkg/a.txt", "data": b"alpha\n"},
            {"name": "pkg/b.txt", "data": b"beta\n"},
        ]

    def compare(self, a: list[Spec], b: list[Spec]) -> TarDiff:
        return compare_reproducible_tars(self.write_tar("a.tar", a), self.write_tar("b.tar", b))


class TestIdentical(ArtifactTestCase):
    def test_identical_archives(self) -> None:
        diff = self.compare(self.base_members(), self.base_members())
        self.assertTrue(diff.identical)
        self.assertEqual(diff, TarDiff((), (), False, ()))
        self.assertEqual(diff.sources, ())

    def test_same_content_different_compression(self) -> None:
        path_a = self.write_tar("a.tar", self.base_members())
        path_b = self.write_tar("b.tar.gz", self.base_members(), mode="w:gz")
        self.assertTrue(compare_reproducible_tars(path_a, path_b).identical)

    def test_empty_archives_are_identical(self) -> None:
        self.assertTrue(self.compare([], []).identical)

    def test_accepts_string_paths(self) -> None:
        path = self.write_tar("a.tar", self.base_members())
        self.assertTrue(compare_reproducible_tars(str(path), str(path)).identical)  # type: ignore[arg-type]

    def test_result_is_frozen(self) -> None:
        diff = self.compare([], [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.order_differs = True  # type: ignore[misc]


class TestDifferences(ArtifactTestCase):
    def test_member_lists(self) -> None:
        b = self.base_members()[:2] + [{"name": "pkg/c.txt"}, {"name": "extra"}]
        diff = self.compare(self.base_members(), b)
        self.assertEqual(diff.only_in_a, ("pkg/b.txt",))
        self.assertEqual(diff.only_in_b, ("extra", "pkg/c.txt"))
        self.assertTrue(diff.order_differs)
        self.assertEqual(diff.differences, ())
        self.assertEqual(diff.sources, ("members", "order"))

    def test_order_only(self) -> None:
        a = self.base_members()
        diff = self.compare(a, [a[0], a[2], a[1]])
        self.assertTrue(diff.order_differs)
        self.assertEqual((diff.only_in_a, diff.only_in_b, diff.differences), ((), (), ()))
        self.assertEqual(diff.sources, ("order",))

    def test_metadata_and_digest_fields(self) -> None:
        b = self.base_members()
        b[1] = {"name": "pkg/a.txt", "data": b"ALPHA\n", "mtime": 1700000000}
        b[2] = {
            "name": "pkg/b.txt",
            "data": b"beta\n",
            "uid": 1000,
            "gid": 100,
            "mode": 0o600,
        }
        diff = self.compare(self.base_members(), b)
        self.assertFalse(diff.order_differs)
        self.assertEqual(
            [(d.name, d.field, d.a, d.b) for d in diff.differences if d.field != "sha256"],
            [
                ("pkg/a.txt", "mtime", 0, 1700000000),
                ("pkg/b.txt", "mode", 0o644, 0o600),
                ("pkg/b.txt", "uid", 0, 1000),
                ("pkg/b.txt", "gid", 0, 100),
            ],
        )
        digests = [d for d in diff.differences if d.field == "sha256"]
        self.assertEqual([d.name for d in digests], ["pkg/a.txt"])
        self.assertRegex(str(digests[0].a), r"^[0-9a-f]{64}$")
        self.assertNotEqual(digests[0].a, digests[0].b)
        self.assertEqual(diff.sources, ("mode", "uid", "gid", "mtime", "sha256"))

    def test_differences_sorted_by_name_then_field(self) -> None:
        a = [{"name": "z"}, {"name": "a"}]
        b = [{"name": "z", "mtime": 5, "uid": 1}, {"name": "a", "gid": 2}]
        diff = self.compare(a, b)
        self.assertEqual(
            [(d.name, d.field) for d in diff.differences],
            [("a", "gid"), ("z", "uid"), ("z", "mtime")],
        )

    def test_type_and_linkname(self) -> None:
        a = [{"name": "link", "type": tarfile.SYMTYPE, "linkname": "a"}, {"name": "x"}]
        b = [
            {"name": "link", "type": tarfile.SYMTYPE, "linkname": "b"},
            {"name": "x", "type": tarfile.DIRTYPE},
        ]
        diff = self.compare(a, b)
        self.assertEqual(
            diff.differences,
            (
                EntryDifference("link", "linkname", "a", "b"),
                EntryDifference("x", "type", "file", "dir"),
                EntryDifference("x", "sha256", diff.differences[2].a, None),
            ),
        )

    def test_duplicate_names_compare_last_occurrence(self) -> None:
        a = [{"name": "f", "data": b"old"}, {"name": "f", "data": b"new"}]
        b = [{"name": "f", "data": b"new"}]
        diff = self.compare(a, b)
        self.assertEqual(diff.differences, ())
        self.assertTrue(diff.order_differs)

    def test_deterministic_results(self) -> None:
        b = [{"name": n, "mtime": 9, "data": n.encode()} for n in ("c", "b", "a")]
        path_a = self.write_tar("a.tar", self.base_members())
        path_b = self.write_tar("b.tar", b)
        first = compare_reproducible_tars(path_a, path_b)
        self.assertEqual(first, compare_reproducible_tars(path_a, path_b))
        self.assertEqual(first.only_in_b, ("a", "b", "c"))


class TestErrors(ArtifactTestCase):
    def assert_unreadable(self, bad: Path, label: str = "path_b") -> None:
        good = self.write_tar("good.tar", self.base_members())
        args = (good, bad) if label == "path_b" else (bad, good)
        with self.assertRaises(TarVerifyError) as ctx:
            compare_reproducible_tars(*args)
        self.assertEqual(str(ctx.exception), f"{label} is not a readable tar archive")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_missing_file(self) -> None:
        self.assert_unreadable(self.root / "missing.tar", label="path_a")

    def test_directory(self) -> None:
        self.assert_unreadable(self.root)

    def test_empty_file(self) -> None:
        bad = self.root / "empty.tar"
        bad.write_bytes(b"")
        self.assert_unreadable(bad)

    def test_garbage_does_not_leak_contents(self) -> None:
        bad = self.root / "secret.tar"
        bad.write_bytes(b"API_TOKEN=hunter2\n" * 100)
        self.assert_unreadable(bad)

    def test_truncated_archive(self) -> None:
        full = self.write_tar("full.tar", [{"name": "big", "data": b"x" * 5000}])
        bad = self.root / "truncated.tar"
        bad.write_bytes(full.read_bytes()[:2048])
        self.assert_unreadable(bad)

    def test_truncated_gzip(self) -> None:
        payload = bytes(range(256)) * 200
        full = self.write_tar("full.tar.gz", [{"name": "big", "data": payload}], "w:gz")
        data = full.read_bytes()
        bad = self.root / "truncated.tar.gz"
        bad.write_bytes(data[: len(data) // 2])
        self.assert_unreadable(bad)


if __name__ == "__main__":
    unittest.main()
