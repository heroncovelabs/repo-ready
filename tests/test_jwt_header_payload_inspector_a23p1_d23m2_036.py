import base64
import unittest

from repo_ready.jwt_header_payload_inspector_a23p1_d23m2_036 import (
    JwtFormatError,
    decode_jwt_segment,
    inspect_jwt,
)

# Well-known RFC 7519 example token (header HS256/JWT, payload sub/name/iat).
RFC_HEADER = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
RFC_PAYLOAD = "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ"
RFC_SIGNATURE = "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"

EMPTY_OBJECT = "e30"  # base64url of b"{}"


def enc(data: bytes) -> str:
    """Encode bytes as unpadded base64url, the test-side reference encoder."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def token(header: str, payload: str, signature: str = "sig") -> str:
    return f"{header}.{payload}.{signature}"


class TestDecodeSegment(unittest.TestCase):
    def test_known_encodings(self) -> None:
        self.assertEqual(decode_jwt_segment("e30"), b"{}")
        self.assertEqual(decode_jwt_segment("QQ"), b"A")
        self.assertEqual(decode_jwt_segment("QUI"), b"AB")
        self.assertEqual(decode_jwt_segment("QUJD"), b"ABC")

    def test_url_safe_characters_accepted(self) -> None:
        # 0xfb 0xff encodes to "-_8" using the URL-safe alphabet.
        self.assertEqual(decode_jwt_segment("-_8"), b"\xfb\xff")

    def test_round_trip_lengths_one_to_eight(self) -> None:
        data = bytes(range(256))
        for length in range(1, 9):
            chunk = data[:length]
            with self.subTest(length=length):
                self.assertEqual(decode_jwt_segment(enc(chunk)), chunk)

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(JwtFormatError):
            decode_jwt_segment("")

    def test_length_one_mod_four_rejected(self) -> None:
        for segment in ("A", "QUJDR", "abcde"):
            with self.subTest(segment=segment):
                with self.assertRaises(JwtFormatError):
                    decode_jwt_segment(segment)

    def test_padding_character_rejected(self) -> None:
        with self.assertRaises(JwtFormatError):
            decode_jwt_segment("QQ==")

    def test_standard_base64_characters_rejected(self) -> None:
        for segment in ("a+b", "a/b", "QU+J", "QU/J"):
            with self.subTest(segment=segment):
                with self.assertRaises(JwtFormatError):
                    decode_jwt_segment(segment)

    def test_whitespace_and_non_ascii_rejected(self) -> None:
        for segment in ("e30\n", " e30", "e3 0", "e3\u00e90"):
            with self.subTest(segment=segment):
                with self.assertRaises(JwtFormatError):
                    decode_jwt_segment(segment)

    def test_non_zero_trailing_bits_rejected(self) -> None:
        # "QQ" is canonical for b"A"; "QR" carries non-zero bits in the last sextet.
        self.assertEqual(decode_jwt_segment("QQ"), b"A")
        with self.assertRaises(JwtFormatError):
            decode_jwt_segment("QR")
        # "e31" is "{}" with a non-zero final sextet.
        with self.assertRaises(JwtFormatError):
            decode_jwt_segment("e31")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            decode_jwt_segment(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decode_jwt_segment(b"e30")  # type: ignore[arg-type]


class TestInspectHappyPath(unittest.TestCase):
    def test_rfc_example_token(self) -> None:
        result = inspect_jwt(token(RFC_HEADER, RFC_PAYLOAD, RFC_SIGNATURE))
        self.assertEqual(result, {
            "header": {"alg": "HS256", "typ": "JWT"},
            "payload": {"sub": "1234567890", "name": "John Doe", "iat": 1516239022},
        })

    def test_empty_signature_allowed(self) -> None:
        self.assertEqual(inspect_jwt(f"{RFC_HEADER}.{RFC_PAYLOAD}.")["header"]["alg"], "HS256")

    def test_signature_not_checked(self) -> None:
        result = inspect_jwt(token(RFC_HEADER, RFC_PAYLOAD, "!!!not-base64!!!"))
        self.assertEqual(result["payload"]["iat"], 1516239022)

    def test_empty_object_segments(self) -> None:
        self.assertEqual(inspect_jwt(token(EMPTY_OBJECT, EMPTY_OBJECT)), {"header": {}, "payload": {}})

    def test_unicode_claim_values(self) -> None:
        payload = enc('{"name":"Zoë ☃"}'.encode("utf-8"))
        self.assertEqual(inspect_jwt(token(EMPTY_OBJECT, payload))["payload"], {"name": "Zoë ☃"})

    def test_nested_values_preserved(self) -> None:
        payload = enc(b'{"roles":["a","b"],"meta":{"n":1.5,"ok":true,"x":null}}')
        self.assertEqual(
            inspect_jwt(token(EMPTY_OBJECT, payload))["payload"],
            {"roles": ["a", "b"], "meta": {"n": 1.5, "ok": True, "x": None}},
        )

    def test_repeated_calls_are_deterministic(self) -> None:
        t = token(RFC_HEADER, RFC_PAYLOAD, RFC_SIGNATURE)
        self.assertEqual(inspect_jwt(t), inspect_jwt(t))


class TestInspectErrors(unittest.TestCase):
    def assert_rejected(self, value: str) -> None:
        with self.assertRaises(JwtFormatError):
            inspect_jwt(value)

    def test_wrong_part_count(self) -> None:
        self.assert_rejected(RFC_HEADER)
        self.assert_rejected(f"{RFC_HEADER}.{RFC_PAYLOAD}")
        self.assert_rejected(f"{RFC_HEADER}.{RFC_PAYLOAD}.a.b")
        self.assert_rejected("")

    def test_empty_header_or_payload(self) -> None:
        self.assert_rejected(f".{RFC_PAYLOAD}.s")
        self.assert_rejected(f"{RFC_HEADER}..s")

    def test_header_not_object(self) -> None:
        for raw in (b"[]", b'"x"', b"1", b"null"):
            with self.subTest(raw=raw):
                self.assert_rejected(token(enc(raw), RFC_PAYLOAD))

    def test_payload_not_object(self) -> None:
        for raw in (b"[1,2]", b"true"):
            with self.subTest(raw=raw):
                self.assert_rejected(token(RFC_HEADER, enc(raw)))

    def test_invalid_json_rejected(self) -> None:
        for raw in (b"{", b'{"a":}', b""):
            with self.subTest(raw=raw):
                self.assert_rejected(token(enc(raw), RFC_PAYLOAD))

    def test_non_standard_constants_rejected(self) -> None:
        for raw in (b'{"a":NaN}', b'{"a":Infinity}', b'{"a":-Infinity}'):
            with self.subTest(raw=raw):
                self.assert_rejected(token(RFC_HEADER, enc(raw)))

    def test_invalid_utf8_rejected(self) -> None:
        raw = b'{"a":"\xff"}'
        self.assert_rejected(token(enc(raw), RFC_PAYLOAD))

    def test_bad_base64_in_either_segment(self) -> None:
        self.assert_rejected(f"{RFC_HEADER}=.{RFC_PAYLOAD}.s")
        self.assert_rejected(f"{RFC_HEADER}.{RFC_PAYLOAD}+.s")

    def test_non_string_token_rejected(self) -> None:
        with self.assertRaises(TypeError):
            inspect_jwt(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            inspect_jwt(b"a.b.c")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
