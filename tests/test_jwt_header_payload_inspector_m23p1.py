import base64
import json
import unittest

from repo_ready.jwt_header_payload_inspector_m23p1 import (
    MAX_SEGMENT_LENGTH,
    MAX_TOKEN_LENGTH,
    JWTParts,
    decode_base64url,
    decode_json_object,
    inspect_jwt,
)


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def segment(value: object) -> str:
    return b64url(json.dumps(value, separators=(",", ":")).encode("utf-8"))


HEADER = {"alg": "HS256", "typ": "JWT"}
PAYLOAD = {"sub": "1234567890", "name": "John Doe", "iat": 1516239022}
SIGNATURE = b64url(b"\x00\x01signature-bytes")
TOKEN = f"{segment(HEADER)}.{segment(PAYLOAD)}.{SIGNATURE}"


class TestInspectJwtHappyPath(unittest.TestCase):
    def test_decodes_header_and_payload(self) -> None:
        parts = inspect_jwt(TOKEN)
        self.assertIsInstance(parts, JWTParts)
        self.assertEqual(parts.header, HEADER)
        self.assertEqual(parts.payload, PAYLOAD)
        self.assertEqual(parts.signature, SIGNATURE)

    def test_is_deterministic(self) -> None:
        self.assertEqual(inspect_jwt(TOKEN), inspect_jwt(TOKEN))

    def test_empty_signature_is_unsecured_token(self) -> None:
        token = f"{segment(HEADER)}.{segment(PAYLOAD)}."
        parts = inspect_jwt(token)
        self.assertEqual(parts.signature, "")
        self.assertEqual(parts.payload, PAYLOAD)

    def test_empty_object_segments(self) -> None:
        token = f"{segment({})}.{segment({})}.sig"
        parts = inspect_jwt(token)
        self.assertEqual(parts.header, {})
        self.assertEqual(parts.payload, {})

    def test_url_safe_characters_are_accepted(self) -> None:
        # 0xfb 0xff encodes to "-_8" in base64url, which uses '-' and '_'.
        self.assertEqual(b64url(b"\xfb\xff"), "-_8")
        self.assertEqual(decode_base64url("-_8"), b"\xfb\xff")
        token = f"{segment(HEADER)}.{segment({'k': 1})}.-_8"
        self.assertEqual(inspect_jwt(token).signature, "-_8")

    def test_unicode_json_values(self) -> None:
        payload = {"name": "Zoë 漢字 🙂"}
        token = f"{segment(HEADER)}.{segment(payload)}.{SIGNATURE}"
        self.assertEqual(inspect_jwt(token).payload, payload)

    def test_nested_values_are_preserved(self) -> None:
        payload = {"roles": ["a", "b"], "meta": {"n": 1, "ok": True, "x": None}}
        token = f"{segment(HEADER)}.{segment(payload)}.{SIGNATURE}"
        self.assertEqual(inspect_jwt(token).payload, payload)

    def test_signature_is_not_verified(self) -> None:
        token = f"{segment(HEADER)}.{segment(PAYLOAD)}.not-a-real-signature"
        self.assertEqual(inspect_jwt(token).payload, PAYLOAD)


class TestInspectJwtStructure(unittest.TestCase):
    def test_rejects_non_string(self) -> None:
        for value in (None, b"a.b.c", 1, ["a", "b", "c"]):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    inspect_jwt(value)  # type: ignore[arg-type]

    def test_rejects_wrong_segment_count(self) -> None:
        h, p = segment(HEADER), segment(PAYLOAD)
        for token in ("", h, f"{h}.{p}", f"{h}.{p}.sig.extra", f"{h}..{p}.sig"):
            with self.subTest(token=token):
                with self.assertRaises(ValueError):
                    inspect_jwt(token)

    def test_rejects_token_over_length_limit(self) -> None:
        token = "a" * (MAX_TOKEN_LENGTH + 1)
        with self.assertRaises(ValueError):
            inspect_jwt(token)

    def test_accepts_maximum_length_signature(self) -> None:
        token = f"{segment(HEADER)}.{segment(PAYLOAD)}.{'A' * MAX_SEGMENT_LENGTH}"
        self.assertLessEqual(len(token), MAX_TOKEN_LENGTH)
        self.assertEqual(inspect_jwt(token).payload, PAYLOAD)

    def test_token_without_dots_fails_on_structure(self) -> None:
        with self.assertRaisesRegex(ValueError, "three dot-separated"):
            inspect_jwt("a" * MAX_TOKEN_LENGTH)

    def test_rejects_empty_header_or_payload(self) -> None:
        h, p = segment(HEADER), segment(PAYLOAD)
        for token in (f".{p}.sig", f"{h}..sig"):
            with self.subTest(token=token):
                with self.assertRaises(ValueError):
                    inspect_jwt(token)

    def test_rejects_invalid_signature_characters(self) -> None:
        h, p = segment(HEADER), segment(PAYLOAD)
        for signature in ("abc=", "ab+c", "ab/c", "ab c", "ab\n", "a" * 4 + "é"):
            with self.subTest(signature=signature):
                with self.assertRaises(ValueError):
                    inspect_jwt(f"{h}.{p}.{signature}")

    def test_rejects_signature_over_segment_limit(self) -> None:
        h, p = segment(HEADER), segment(PAYLOAD)
        with self.assertRaises(ValueError):
            inspect_jwt(f"{h}.{p}.{'A' * (MAX_SEGMENT_LENGTH + 1)}")


class TestBase64UrlStrictness(unittest.TestCase):
    def test_decodes_canonical_values(self) -> None:
        for raw in (b"f", b"fo", b"foo", b"foob", b"\x00\xff\x10"):
            with self.subTest(raw=raw):
                self.assertEqual(decode_base64url(b64url(raw)), raw)
        self.assertEqual(decode_base64url("Zm8"), b"fo")

    def test_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            decode_base64url("")

    def test_rejects_padding(self) -> None:
        for value in ("Zg==", "Zm8=", "Zm9v="):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    decode_base64url(value)

    def test_rejects_standard_base64_alphabet(self) -> None:
        for value in ("a+b/", "ab+c", "ab/c"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    decode_base64url(value)

    def test_rejects_whitespace_and_newlines(self) -> None:
        for value in ("Zm9v\n", " Zm9v", "Zm 9v", "Zm9v\r"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    decode_base64url(value)

    def test_rejects_impossible_length(self) -> None:
        for value in ("A", "AAAAA", "AAAAAAAAA"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    decode_base64url(value)

    def test_rejects_non_canonical_trailing_bits(self) -> None:
        # "Zh" carries non-zero bits after the single decoded byte; canonical is "Zg".
        with self.assertRaisesRegex(ValueError, "not canonical"):
            decode_base64url("Zh")
        # "Zm9" carries non-zero trailing bits after "fo"; canonical is "Zm8".
        with self.assertRaisesRegex(ValueError, "not canonical"):
            decode_base64url("Zm9")

    def test_rejects_non_string(self) -> None:
        for value in (None, 12, b"Zm9v"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    decode_base64url(value)  # type: ignore[arg-type]

    def test_name_appears_in_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "header"):
            decode_base64url("", "header")


class TestDecodeJsonObject(unittest.TestCase):
    def test_decodes_object(self) -> None:
        self.assertEqual(decode_json_object(segment({"a": 1})), {"a": 1})

    def test_rejects_non_object_json(self) -> None:
        for value in ([], [1], "text", 1, 1.5, True, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "must be a JSON object"):
                    decode_json_object(segment(value), "payload")

    def test_rejects_invalid_json(self) -> None:
        for raw in (b"{", b"{'a': 1}", b"nul", b"{\"a\":1} trailing"):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, "not valid JSON"):
                    decode_json_object(b64url(raw), "header")

    def test_rejects_non_utf8(self) -> None:
        with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
            decode_json_object(b64url(b'{"a":"\xff"}'), "header")

    def test_rejects_nan_and_infinity_constants(self) -> None:
        for raw in (b'{"a":NaN}', b'{"a":Infinity}', b'{"a":-Infinity}'):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, "not valid JSON"):
                    decode_json_object(b64url(raw), "payload")

    def test_rejects_invalid_base64_inside_segment(self) -> None:
        with self.assertRaisesRegex(ValueError, "payload"):
            decode_json_object("e30=", "payload")


class TestErrorMessages(unittest.TestCase):
    def test_header_and_payload_are_named(self) -> None:
        h, p = segment(HEADER), segment(PAYLOAD)
        with self.assertRaisesRegex(ValueError, "header"):
            inspect_jwt(f"{segment([])}.{p}.sig")
        with self.assertRaisesRegex(ValueError, "payload"):
            inspect_jwt(f"{h}.{segment([])}.sig")

    def test_is_stable_across_calls(self) -> None:
        bad = f"{segment([])}.{segment(PAYLOAD)}.sig"
        messages = set()
        for _ in range(3):
            with self.assertRaises(ValueError) as ctx:
                inspect_jwt(bad)
            messages.add(str(ctx.exception))
        self.assertEqual(len(messages), 1)


if __name__ == "__main__":
    unittest.main()
