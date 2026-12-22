import hashlib
import json
import unittest

from repo_ready.pg_ddl_snapshot_manifest_signer import (
    SIGNATURE,
    ManifestEntry,
    SnapshotManifest,
    buildSnapshotManifest,
    verifySnapshotManifest,
)

FILES = {
    "db/schema.sql": b"CREATE TABLE jobs (id integer PRIMARY KEY);\n",
    "db/schema.sql.meta.json": b'{"lsn":"0/16B3748"}\n',
    "db/full.dump": b"PGDMP\x00\x01binary",
    "db/full.dump.toc": b"; table of contents\n",
}
HEADER = {"snapshot_id": "nightly-2026-12-22", "captured_at": "2026-12-22T03:00:00Z"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TestBuildSnapshotManifest(unittest.TestCase):
    def test_entries_are_sorted_and_classified(self) -> None:
        manifest = buildSnapshotManifest(FILES, **HEADER)
        self.assertEqual(
            manifest.entries,
            (
                ManifestEntry("db/full.dump", "export", 13, sha(FILES["db/full.dump"])),
                ManifestEntry(
                    "db/full.dump.toc", "sidecar", 20, sha(FILES["db/full.dump.toc"]), "db/full.dump"
                ),
                ManifestEntry("db/schema.sql", "export", 44, sha(FILES["db/schema.sql"])),
                ManifestEntry(
                    "db/schema.sql.meta.json",
                    "sidecar",
                    20,
                    sha(FILES["db/schema.sql.meta.json"]),
                    "db/schema.sql",
                ),
            ),
        )
        self.assertEqual(manifest.visibility, "private repo")

    def test_independent_of_input_order(self) -> None:
        reversed_files = dict(reversed(list(FILES.items())))
        first = buildSnapshotManifest(FILES, **HEADER)
        second = buildSnapshotManifest(reversed_files, **HEADER)
        self.assertEqual(first, second)
        self.assertEqual(first.to_json(), second.to_json())
        self.assertEqual(first.digest, second.digest)

    def test_sidecar_attaches_to_longest_export(self) -> None:
        files = {"a.sql": b"1", "a.sql.gz": b"2", "a.sql.gz.sha256": b"3"}
        manifest = buildSnapshotManifest(files, **HEADER)
        by_path = {entry.path: entry for entry in manifest.entries}
        self.assertEqual(by_path["a.sql.gz"].role, "export")
        self.assertEqual(by_path["a.sql.gz.sha256"].export, "a.sql.gz")

    def test_empty_export_and_bytearray(self) -> None:
        manifest = buildSnapshotManifest({"empty.sql": bytearray()}, **HEADER)
        self.assertEqual(manifest.entries, (ManifestEntry("empty.sql", "export", 0, sha(b"")),))

    def test_public_repo_visibility(self) -> None:
        manifest = buildSnapshotManifest(FILES, visibility="public repo", **HEADER)
        self.assertEqual(manifest.to_dict()["visibility"], "public repo")


class TestSerialisation(unittest.TestCase):
    def test_canonical_json_and_digest(self) -> None:
        manifest = buildSnapshotManifest({"x.sql": b"select 1;"}, **HEADER)
        expected = (
            '{"captured_at":"2026-12-22T03:00:00Z","entries":[{"export":null,"path":"x.sql",'
            '"role":"export","sha256":"' + sha(b"select 1;") + '","size":9}],'
            '"snapshot_id":"nightly-2026-12-22","version":1,"visibility":"private repo"}'
        )
        self.assertEqual(manifest.to_json(), expected)
        self.assertEqual(manifest.digest, sha(expected.encode("ascii")))
        self.assertEqual(json.loads(manifest.to_json()), manifest.to_dict())

    def test_digest_changes_with_content_and_header(self) -> None:
        base = buildSnapshotManifest(FILES, **HEADER)
        changed = dict(FILES, **{"db/schema.sql": b"CREATE TABLE jobs ();\n"})
        self.assertNotEqual(base.digest, buildSnapshotManifest(changed, **HEADER).digest)
        later = dict(HEADER, captured_at="2026-12-22T03:00:01Z")
        self.assertNotEqual(base.digest, buildSnapshotManifest(FILES, **later).digest)

    def test_render_is_signed(self) -> None:
        manifest = buildSnapshotManifest({"x.sql": b"select 1;"}, visibility="public repo", **HEADER)
        self.assertEqual(SIGNATURE, "The Ormas team")
        self.assertEqual(
            manifest.render(),
            "# Snapshot nightly-2026-12-22 captured 2026-12-22T03:00:00Z (public repo)\n"
            f"{sha(b'select 1;')}  x.sql\n"
            f"# Manifest digest: sha256:{manifest.digest}\n"
            "# Signed: The Ormas team\n",
        )


class TestInvalidInput(unittest.TestCase):
    def test_files_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            buildSnapshotManifest([("x.sql", b"")], **HEADER)  # type: ignore[arg-type]

    def test_contents_must_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            buildSnapshotManifest({"x.sql": "select 1;"}, **HEADER)  # type: ignore[dict-item]

    def test_bad_paths(self) -> None:
        for path in ["", "/abs.sql", "a//b.sql", "./x.sql", "../x.sql", "a\\b.sql", "dir/", 7]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                buildSnapshotManifest({path: b""}, **HEADER)  # type: ignore[dict-item]

    def test_requires_an_export(self) -> None:
        with self.assertRaises(ValueError):
            buildSnapshotManifest({}, **HEADER)

    def test_orphan_file_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "neither an export nor a sidecar"):
            buildSnapshotManifest({"x.sql": b"", "notes.txt": b""}, **HEADER)

    def test_bad_snapshot_id(self) -> None:
        for snapshot_id in ["", "-x", "a b", None]:
            with self.subTest(snapshot_id=snapshot_id), self.assertRaises(ValueError):
                buildSnapshotManifest(FILES, snapshot_id=snapshot_id, captured_at="2026-12-22T03:00:00Z")  # type: ignore[arg-type]

    def test_bad_captured_at(self) -> None:
        for captured_at in ["2026-12-22", "2026-12-22T03:00:00+00:00", "2026-02-30T00:00:00Z", None]:
            with self.subTest(captured_at=captured_at), self.assertRaises(ValueError):
                buildSnapshotManifest(FILES, snapshot_id="s1", captured_at=captured_at)  # type: ignore[arg-type]

    def test_bad_visibility(self) -> None:
        with self.assertRaises(ValueError):
            buildSnapshotManifest(FILES, visibility="internal", **HEADER)


class TestVerifySnapshotManifest(unittest.TestCase):
    def test_matching_files(self) -> None:
        manifest = buildSnapshotManifest(FILES, **HEADER)
        self.assertEqual(
            verifySnapshotManifest(manifest, FILES),
            {"missing": (), "unexpected": (), "mismatched": ()},
        )

    def test_reports_differences(self) -> None:
        manifest = buildSnapshotManifest(FILES, **HEADER)
        files = dict(FILES)
        del files["db/full.dump.toc"]
        files["db/schema.sql"] = b"tampered"
        files["db/extra.sql"] = b""
        self.assertEqual(
            verifySnapshotManifest(manifest, files),
            {
                "missing": ("db/full.dump.toc",),
                "unexpected": ("db/extra.sql",),
                "mismatched": ("db/schema.sql",),
            },
        )

    def test_invalid_input(self) -> None:
        manifest = SnapshotManifest("s1", "2026-12-22T03:00:00Z", "private repo", ())
        with self.assertRaises(TypeError):
            verifySnapshotManifest(manifest, None)  # type: ignore[arg-type]
        listed = buildSnapshotManifest({"x.sql": b""}, **HEADER)
        with self.assertRaises(TypeError):
            verifySnapshotManifest(listed, {"x.sql": ""})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
