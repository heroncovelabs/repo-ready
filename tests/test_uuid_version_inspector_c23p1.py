import dataclasses
import json
import unittest

from repo_ready.uuid_version_inspector_c23p1 import UuidInfo, inspect_uuid

# RFC 9562 Appendix A.6 example: 2022-02-22T19:22:22.000Z.
V7 = "017f22e2-79b0-7cc3-98c4-dc0c0c07398f"
V7_MS = 1_645_557_742_000


def _with_digits(version: str = "4", variant: str = "8") -> str:
    return f"01234567-89ab-{version}def-{variant}123-456789abcdef"


class TestInspectUuid(unittest.TestCase):
    def test_rfc_v7_vector(self) -> None:
        self.assertEqual(inspect_uuid(V7), UuidInfo(V7, "rfc9562", 7, V7_MS))

    def test_uppercase_is_normalised(self) -> None:
        self.assertEqual(inspect_uuid(V7.upper()), inspect_uuid(V7))

    def test_v7_timestamp_bounds(self) -> None:
        cases = {
            "00000000-0000-7000-8000-000000000000": 0,
            "00000000-0001-7000-8000-000000000000": 1,
            "ffffffff-ffff-7fff-bfff-ffffffffffff": 2**48 - 1,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(inspect_uuid(text).timestamp_ms, expected)

    def test_every_version_nibble(self) -> None:
        for version in range(16):
            with self.subTest(version=version):
                info = inspect_uuid(_with_digits(version=f"{version:x}"))
                self.assertEqual(info.version, version)
                self.assertEqual(info.timestamp_ms is not None, version == 7)

    def test_rfc_v1_and_v4_vectors_have_no_timestamp(self) -> None:
        cases = {
            "c232ab00-9414-11ec-b3c8-9f6bdeced846": 1,
            "919108f7-52d1-4320-9bac-f847db4148a8": 4,
        }
        for text, version in cases.items():
            with self.subTest(text=text):
                info = inspect_uuid(text)
                self.assertEqual(info.version, version)
                self.assertIsNone(info.timestamp_ms)

    def test_every_variant_nibble(self) -> None:
        expected = ["ncs"] * 8 + ["rfc9562"] * 4 + ["microsoft"] * 2 + ["future"] * 2
        for nibble, variant in enumerate(expected):
            with self.subTest(nibble=nibble):
                info = inspect_uuid(_with_digits(variant=f"{nibble:x}"))
                self.assertEqual(info.variant, variant)

    def test_other_variants_have_no_version_or_timestamp(self) -> None:
        for nibble in "07cdef":
            with self.subTest(nibble=nibble):
                info = inspect_uuid(_with_digits(version="7", variant=nibble))
                self.assertIsNone(info.version)
                self.assertIsNone(info.timestamp_ms)

    def test_nil_and_max(self) -> None:
        nil = "00000000-0000-0000-0000-000000000000"
        maximum = "ffffffff-ffff-ffff-ffff-ffffffffffff"
        self.assertEqual(inspect_uuid(nil), UuidInfo(nil, "ncs", None, None))
        self.assertEqual(
            inspect_uuid(maximum), UuidInfo(maximum, "future", None, None)
        )

    def test_non_canonical_strings_are_rejected(self) -> None:
        cases = [
            "",
            V7.replace("-", ""),
            f"{{{V7}}}",
            f"urn:uuid:{V7}",
            f" {V7}",
            f"{V7} ",
            f"{V7}\n",
            V7[:-1],
            f"{V7}0",
            "g" + V7[1:],
            V7.replace("-", "_"),
            "017f22e27-9b0-7cc3-98c4-dc0c0c07398f",
            "\uff10" + V7[1:],
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    inspect_uuid(text)

    def test_non_strings_are_rejected(self) -> None:
        for value in (None, 0, V7.encode()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    inspect_uuid(value)  # type: ignore[arg-type]

    def test_to_dict_is_json_serialisable(self) -> None:
        payload = inspect_uuid(V7).to_dict()
        self.assertEqual(
            json.loads(json.dumps(payload)),
            {"uuid": V7, "variant": "rfc9562", "version": 7, "timestamp_ms": V7_MS},
        )

    def test_result_is_immutable(self) -> None:
        info = inspect_uuid(V7)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            info.version = 4  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
