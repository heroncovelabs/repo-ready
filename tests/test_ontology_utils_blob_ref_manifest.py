import dataclasses
import io
import json
import unittest

from repo_ready.ontology_utils_blob_ref_manifest import (
    MAX_SIZE,
    BlobRef,
    BlobRefError,
    BlobRefManifest,
)

EMPTY = "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
ABC = "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
TEXT = "text/plain"


class TestBlobRef(unittest.TestCase):
    def test_from_bytes_known_vectors(self) -> None:
        self.assertEqual(BlobRef.from_bytes(b"", TEXT), BlobRef(EMPTY, 0, TEXT))
        self.assertEqual(BlobRef.from_bytes(b"abc", TEXT), BlobRef(ABC, 3, TEXT))

    def test_size_counts_bytes_not_items(self) -> None:
        view = memoryview(b"abcd").cast("H")
        self.assertEqual(BlobRef.from_bytes(view, TEXT).size, 4)

    def test_from_stream_matches_from_bytes_across_chunks(self) -> None:
        data = bytes(range(256)) * 1000
        self.assertEqual(
            BlobRef.from_stream(io.BytesIO(data), TEXT), BlobRef.from_bytes(data, TEXT)
        )

    def test_matches(self) -> None:
        ref = BlobRef(ABC, 3, TEXT)
        self.assertTrue(ref.matches(b"abc"))
        self.assertFalse(ref.matches(b"abd"))
        self.assertFalse(BlobRef(ABC, 4, TEXT).matches(b"abc"))

    def test_invalid_digest(self) -> None:
        hexpart = ABC.removeprefix("sha256:")
        for bad in (
            "",
            hexpart,
            "sha512:" + hexpart,
            "sha256:" + hexpart.upper(),
            "sha256:" + hexpart[:-1],
            ABC + "0",
            ABC + "\n",
            "sha256:" + "g" * 64,
            None,
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(BlobRefError, "^digest"):
                BlobRef(bad, 0, TEXT)  # type: ignore[arg-type]

    def test_size_bounds(self) -> None:
        self.assertEqual(BlobRef(ABC, MAX_SIZE, TEXT).size, MAX_SIZE)
        for bad in (-1, MAX_SIZE + 1, True, 1.0, "1", None):
            with self.subTest(bad=bad), self.assertRaisesRegex(BlobRefError, "^size"):
                BlobRef(ABC, bad, TEXT)  # type: ignore[arg-type]

    def test_valid_media_types_are_lowercased(self) -> None:
        for value in (
            "application/octet-stream",
            "application/vnd.oci.image.manifest.v1+json",
            "Image/PNG",
            "a/" + "b" * 127,
        ):
            with self.subTest(value=value):
                self.assertEqual(BlobRef(ABC, 3, value).media_type, value.lower())

    def test_invalid_media_types(self) -> None:
        for bad in (
            "",
            "text",
            "text/",
            "/plain",
            "text/plain/x",
            "text/*",
            "*/*",
            "text/plain; charset=utf-8",
            " text/plain",
            "text/plain\n",
            "text/pl\u00e4in",
            ".text/plain",
            "a/" + "b" * 128,
            None,
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(BlobRefError, "^media_type"):
                BlobRef(ABC, 3, bad)  # type: ignore[arg-type]

    def test_errors_do_not_echo_input(self) -> None:
        with self.assertRaises(BlobRefError) as ctx:
            BlobRef("hunter2", 0, TEXT)
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_dict_round_trip_and_strict_keys(self) -> None:
        ref = BlobRef(ABC, 3, TEXT)
        self.assertEqual(BlobRef.from_dict(ref.to_dict()), ref)
        for bad in ([], {"digest": ABC, "size": 3}, {**ref.to_dict(), "url": "x"}):
            with self.subTest(bad=bad), self.assertRaises(BlobRefError):
                BlobRef.from_dict(bad)

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            BlobRef(ABC, 3, TEXT).size = 4  # type: ignore[misc]


class TestBlobRefManifest(unittest.TestCase):
    def setUp(self) -> None:
        self.abc = BlobRef(ABC, 3, TEXT)
        self.empty = BlobRef(EMPTY, 0, TEXT)

    def test_order_and_duplicates_do_not_matter(self) -> None:
        first = BlobRefManifest.of([self.empty, self.abc, self.empty])
        second = BlobRefManifest.of(iter([self.abc, self.empty]))
        self.assertEqual(first, second)
        self.assertEqual(first.blobs, (self.abc, self.empty))
        self.assertEqual(first.to_json(), second.to_json())
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.total_size, 3)

    def test_canonical_json(self) -> None:
        self.assertEqual(
            BlobRefManifest.of([self.abc]).to_json(),
            '{"blobs":[{"digest":"' + ABC + '","media_type":"text/plain","size":3}],'
            '"schema_version":"1"}',
        )

    def test_digest_addresses_canonical_json(self) -> None:
        manifest = BlobRefManifest.of([self.abc])
        encoded = manifest.to_json().encode("ascii")
        self.assertTrue(BlobRef.from_bytes(encoded, "application/json").digest == manifest.digest)
        self.assertNotEqual(manifest.digest, BlobRefManifest().digest)

    def test_json_round_trip(self) -> None:
        for manifest in (BlobRefManifest(), BlobRefManifest.of([self.abc, self.empty])):
            with self.subTest(manifest=manifest):
                self.assertEqual(BlobRefManifest.from_json(manifest.to_json()), manifest)

    def test_get(self) -> None:
        manifest = BlobRefManifest.of([self.abc])
        self.assertEqual(manifest.get(ABC), self.abc)
        self.assertIsNone(manifest.get(EMPTY))

    def test_conflicting_metadata_rejected(self) -> None:
        for other in (BlobRef(ABC, 4, TEXT), BlobRef(ABC, 3, "text/csv")):
            with self.subTest(other=other), self.assertRaisesRegex(BlobRefError, "conflicting"):
                BlobRefManifest.of([self.abc, other])

    def test_non_ref_rejected(self) -> None:
        with self.assertRaises(BlobRefError):
            BlobRefManifest.of([self.abc.to_dict()])  # type: ignore[list-item]

    def test_invalid_documents(self) -> None:
        blob = self.abc.to_dict()
        documents = [
            "",
            "{",
            "[]",
            "[" * 100_000,
            json.dumps({"blobs": []}),
            json.dumps({"schema_version": "2", "blobs": []}),
            json.dumps({"schema_version": 1, "blobs": []}),
            json.dumps({"schema_version": "1", "blobs": {}}),
            json.dumps({"schema_version": "1", "blobs": [], "extra": 0}),
            json.dumps({"schema_version": "1", "blobs": [{**blob, "size": -1}]}),
            '{"schema_version":"1","blobs":[],"blobs":[]}',
        ]
        for text in documents:
            with self.subTest(text=text[:80]), self.assertRaises(BlobRefError):
                BlobRefManifest.from_json(text)

    def test_decode_error_is_not_chained(self) -> None:
        with self.assertRaises(BlobRefError) as ctx:
            BlobRefManifest.from_json("hunter2")
        self.assertIsNone(ctx.exception.__cause__)
        self.assertTrue(ctx.exception.__suppress_context__)


if __name__ == "__main__":
    unittest.main()
