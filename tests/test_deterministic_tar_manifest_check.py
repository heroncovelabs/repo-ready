"""Tests for the reproducible build archive manifest checker."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from repo_ready.deterministic_tar_manifest_check import (
    TarManifestError,
    check_deterministic_tar_manifest,
    read_manifest,
)

EPOCH = 1_700_000_000


def member(name, data=b"public repo\n", *, mtime=EPOCH, kind=tarfile.REGTYPE, link=""):
    info = tarfile.TarInfo(name)
    info.type = kind
    info.mtime = mtime
    info.linkname = link
    info.size = len(data) if kind == tarfile.REGTYPE else 0
    return info, data


class DeterministicTarManifestTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def build(self, filename, members, mode="w"):
        path = self.root / filename
        with tarfile.open(path, mode, format=tarfile.PAX_FORMAT) as archive:
            for info, data in members:
                archive.addfile(info, io.BytesIO(data) if info.isreg() else None)
        return path

    def check(self, first, second, **options):
        return check_deterministic_tar_manifest(
            self.build("a.tar", first), self.build("b.tar", second), **options
        )

    def summary(self, report):
        return [(f.code, f.build, f.path) for f in report.findings]

    def test_identical_builds_pass(self):
        members = [
            member("pkg", kind=tarfile.DIRTYPE),
            member("pkg/Graded.txt", b"Graded\n"),
            member("pkg/link", kind=tarfile.SYMTYPE, link="Graded.txt"),
        ]
        report = self.check(members, members, fixed_mtime=EPOCH)
        self.assertTrue(report.passed)
        self.assertEqual(report.fixed_mtime, EPOCH)
        self.assertEqual(report.manifest_a, report.manifest_b)
        self.assertEqual(
            [(e.path, e.kind, e.linkname) for e in report.manifest_a],
            [
                ("pkg", "dir", None),
                ("pkg/Graded.txt", "file", None),
                ("pkg/link", "symlink", "Graded.txt"),
            ],
        )
        self.assertEqual(
            report.manifest_a[1].sha256, hashlib.sha256(b"Graded\n").hexdigest()
        )

    def test_compressed_builds_pass(self):
        for mode in ("w:gz", "w:bz2", "w:xz"):
            with self.subTest(mode=mode):
                path = self.build("c.tar", [member("private repo")], mode)
                self.assertTrue(check_deterministic_tar_manifest(path, path).passed)

    def test_sorted_order_is_by_full_path_bytes(self):
        members = [member("a"), member("a.txt"), member("a/b")]
        self.assertTrue(self.check(members, members).passed)

    def test_unsorted_paths_are_reported_per_build(self):
        report = self.check(
            [member("a"), member("b")], [member("b"), member("a")]
        )
        self.assertEqual(self.summary(report), [("unsorted_path", "b", "a")])

    def test_duplicate_path_is_reported(self):
        members = [member("a"), member("a")]
        report = self.check(members, members)
        self.assertEqual(
            self.summary(report),
            [("duplicate_path", "a", "a"), ("duplicate_path", "b", "a")],
        )

    def test_mtime_must_match_explicit_value(self):
        members = [member("a", mtime=0)]
        report = self.check(members, members, fixed_mtime=EPOCH)
        self.assertEqual(
            self.summary(report),
            [("mtime_not_fixed", "a", "a"), ("mtime_not_fixed", "b", "a")],
        )

    def test_inferred_mtime_applies_to_both_builds(self):
        report = self.check(
            [member("a"), member("b")],
            [member("a"), member("b", mtime=EPOCH + 1)],
        )
        self.assertEqual(report.fixed_mtime, EPOCH)
        self.assertEqual(self.summary(report), [("mtime_not_fixed", "b", "b")])

    def test_fractional_mtime_is_not_fixed(self):
        members = [member("a", mtime=EPOCH + 0.5)]
        report = self.check(members, members, fixed_mtime=EPOCH)
        self.assertEqual(len(report.findings), 2)

    def test_content_digest_mismatch(self):
        report = self.check(
            [member("a", b"public repo")], [member("a", b"private repo")]
        )
        self.assertEqual(self.summary(report), [("digest_mismatch", "both", "a")])

    def test_missing_members_name_the_build_lacking_them(self):
        report = self.check(
            [member("a"), member("b")], [member("a"), member("c")]
        )
        self.assertEqual(
            self.summary(report),
            [("missing_member", "b", "b"), ("missing_member", "a", "c")],
        )

    def test_type_and_link_mismatch(self):
        report = self.check(
            [
                member("a", kind=tarfile.DIRTYPE),
                member("b", kind=tarfile.SYMTYPE, link="x"),
            ],
            [
                member("a", kind=tarfile.FIFOTYPE),
                member("b", kind=tarfile.SYMTYPE, link="y"),
            ],
        )
        self.assertEqual(
            self.summary(report),
            [("link_mismatch", "both", "b"), ("type_mismatch", "both", "a")],
        )

    def test_empty_archives_do_not_pass(self):
        report = self.check([], [])
        self.assertIsNone(report.fixed_mtime)
        self.assertEqual(
            self.summary(report),
            [("empty_archive", "a", ""), ("empty_archive", "b", "")],
        )

    def test_report_is_serialisable_and_free_of_host_paths(self):
        first = [member("b"), member("a", b"1")]
        second = [member("b"), member("a", b"2")]
        report = self.check(first, second)
        self.assertEqual(report, self.check(first, second))
        document = json.dumps(report.to_dict(), sort_keys=True)
        self.assertIn('"status": "FAIL"', document)
        self.assertNotIn(str(self.root), document)

    def test_invalid_fixed_mtime(self):
        path = self.build("a.tar", [member("a")])
        for value in (-1, 1.5, True, "0"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                check_deterministic_tar_manifest(path, path, fixed_mtime=value)

    def test_unreadable_inputs(self):
        garbage = self.root / "garbage.tar"
        garbage.write_bytes(b"private repo, not an archive" * 40)
        empty = self.root / "empty.tar"
        empty.write_bytes(b"")
        for path in (garbage, empty, self.root, self.root / "absent.tar"):
            with self.subTest(path=path.name), self.assertRaises(TarManifestError) as ctx:
                read_manifest(path)
            self.assertNotIn(str(self.root), str(ctx.exception))

    def test_damaged_archives_are_rejected(self):
        data = self.build("a.tar", [member("a"), member("b")]).read_bytes()
        # Each member occupies one header block and one data block.
        second_header = 2 * tarfile.BLOCKSIZE
        corrupt = bytearray(data)
        corrupt[second_header] ^= 0xFF
        cases = {
            "corrupt header": bytes(corrupt),
            "no end marker": data[: 2 * second_header],
            "partial header": data[: second_header + 100],
            "partial data": data[: second_header + tarfile.BLOCKSIZE + 1],
        }
        for label, payload in cases.items():
            path = self.root / "damaged.tar"
            path.write_bytes(payload)
            with self.subTest(label), self.assertRaises(TarManifestError):
                read_manifest(path)

    def test_truncated_compressed_archive_is_rejected(self):
        path = self.build("a.tar.gz", [member("a")], "w:gz")
        path.write_bytes(path.read_bytes()[:-12])
        with self.assertRaises(TarManifestError):
            read_manifest(path)


if __name__ == "__main__":
    unittest.main()
