import base64
import json
import unittest

from repo_ready.jwt_header_payload_inspector_a23p1 import (
    JWTInspectionError,
    decode_base64url_segment,
    inspect_jwt,
)

# Standard unsecured header {"alg":"none"}.
HEADER_NONE = "eyJhbGciOiJub25lIn0"


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def jwt_from_json(header: object, payload: object, signature: str = "") -> str:
    return ".".join(
        [
            b64(json.dumps(header).encode("utf-8")),
            b64(json.dumps(payload).encode("utf-8")),
            signature,
        ]
    )


class TestHappyPath(unittest.TestCase):
    def test_unsecured_token_decodes_header_and_payload(self) -> None:
        payload = {"sub": "1234567890", "name": "John Doe", "iat": 1516239022}
        token = f"{HEADER_NONE}.{b64(json.dumps(payload).encode('utf-8'))}."

        result = inspect_jwt(token)

        self.assertEqual(
            result,
            {
                "header": {"alg": "none"},
                "payload": {"sub": "1234567890", "name": "John Doe", "iat": 1516239022},
                "signature_present": False,
            },
        )

    def test_signed_token_reports_signature_present(self) -> None:
        token = jwt_from_json({"alg": "HS256", "typ": "JWT"}, {"exp": 10}, "abc_-DEF0")

        result = inspect_jwt(token)

        self.assertEqual(result["header"], {"alg": "HS256", "typ": "JWT"})
        self.assertEqual(result["payload"], {"exp": 10})
        self.assertIs(result["signature_present"], True)

    def test_empty_objects_are_accepted(self) -> None:
        token = jwt_from_json({}, {}, "s")

        result = inspect_jwt(token)

        self.assertEqual(result, {"header": {}, "payload": {}, "signature_present": True})

    def test_unicode_payload_round_trips(self) -> None:
        token = jwt_from_json({"alg": "none"}, {"name": "Zoë"})

        self.assertEqual(inspect_jwt(token)["payload"], {"name": "Zoë"})

    def test_result_is_deterministic(self) -> None:
        token = jwt_from_json({"alg": "none"}, {"b": 2, "a": 1})

        self.assertEqual(inspect_jwt(token), inspect_jwt(token))

    def test_signature_is_not_verified(self) -> None:
        token = jwt_from_json({"alg": "HS256"}, {"sub": "x"}, "not-a-real-signature")

        self.assertEqual(inspect_jwt(token)["payload"], {"sub": "x"})


class TestDecodeBase64urlSegment(unittest.TestCase):
    def test_canonical_segments_decode(self) -> None:
        self.assertEqual(decode_base64url_segment("QQ"), b"A")
        self.assertEqual(decode_base64url_segment("_w"), b"\xff")
        self.assertEqual(decode_base64url_segment(HEADER_NONE), b'{"alg":"none"}')

    def test_non_canonical_trailing_bits_are_rejected(self) -> None:
        # "QR" decodes to b"A" but re-encodes as "QQ", so the trailing bits differ.
        with self.assertRaises(JWTInspectionError):
            decode_base64url_segment("QR", name="header")

    def test_impossible_length_is_rejected(self) -> None:
        with self.assertRaises(JWTInspectionError):
            decode_base64url_segment("abcde")

    def test_empty_segment_is_rejected(self) -> None:
        with self.assertRaisesRegex(JWTInspectionError, "segment is empty"):
            decode_base64url_segment("")

    def test_padding_is_rejected(self) -> None:
        with self.assertRaises(JWTInspectionError):
            decode_base64url_segment("QQ==")

    def test_standard_base64_characters_are_rejected(self) -> None:
        for segment in ("ab+c", "ab/c"):
            with self.subTest(segment=segment):
                with self.assertRaises(JWTInspectionError):
                    decode_base64url_segment(segment)

    def test_whitespace_is_rejected(self) -> None:
        for segment in (" QQ", "QQ ", "Q\nQ"):
            with self.subTest(segment=segment):
                with self.assertRaises(JWTInspectionError):
                    decode_base64url_segment(segment)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            decode_base64url_segment(b"QQ")  # type: ignore[arg-type]


class TestTokenStructure(unittest.TestCase):
    def test_non_string_token_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            inspect_jwt(None)  # type: ignore[arg-type]

    def test_wrong_segment_count_is_rejected(self) -> None:
        for token in ("", HEADER_NONE, f"{HEADER_NONE}.QQ", f"{HEADER_NONE}.QQ..QQ"):
            with self.subTest(token=token):
                with self.assertRaisesRegex(JWTInspectionError, "3 dot-separated"):
                    inspect_jwt(token)

    def test_empty_header_or_payload_is_rejected(self) -> None:
        payload = b64(b'{"a":1}')
        with self.assertRaises(JWTInspectionError):
            inspect_jwt(f".{payload}.")
        with self.assertRaises(JWTInspectionError):
            inspect_jwt(f"{HEADER_NONE}..")

    def test_surrounding_whitespace_is_rejected(self) -> None:
        token = jwt_from_json({"alg": "none"}, {"a": 1})
        with self.assertRaises(JWTInspectionError):
            inspect_jwt(f" {token}")
        with self.assertRaises(JWTInspectionError):
            inspect_jwt(f"{token}\n")

    def test_padded_payload_is_rejected(self) -> None:
        token = f"{HEADER_NONE}.{b64(b'{}')}=.sig"
        with self.assertRaises(JWTInspectionError):
            inspect_jwt(token)

    def test_malformed_signature_is_rejected(self) -> None:
        for signature in ("sig=", "si+g", "si/g", "s ig"):
            with self.subTest(signature=signature):
                token = f"{HEADER_NONE}.{b64(b'{}')}.{signature}"
                with self.assertRaisesRegex(JWTInspectionError, "signature"):
                    inspect_jwt(token)


class TestJsonObjectChecks(unittest.TestCase):
    def test_non_object_json_is_rejected(self) -> None:
        for value in ("[1]", '"text"', "null", "1", "true"):
            with self.subTest(value=value):
                payload = b64(value.encode("utf-8"))
                with self.assertRaisesRegex(JWTInspectionError, "must be a JSON object"):
                    inspect_jwt(f"{HEADER_NONE}.{payload}.")

    def test_non_object_header_is_rejected_with_header_label(self) -> None:
        header = b64(b"[]")
        with self.assertRaisesRegex(JWTInspectionError, "^header must be"):
            inspect_jwt(f"{header}.{b64(b'{}')}.")

    def test_invalid_json_is_rejected(self) -> None:
        for value in ("{", '{"a":}', "{'a':1}"):
            with self.subTest(value=value):
                payload = b64(value.encode("utf-8"))
                with self.assertRaisesRegex(JWTInspectionError, "not valid JSON"):
                    inspect_jwt(f"{HEADER_NONE}.{payload}.")

    def test_non_finite_constants_are_rejected(self) -> None:
        for value in ('{"a":NaN}', '{"a":Infinity}', '{"a":-Infinity}'):
            with self.subTest(value=value):
                payload = b64(value.encode("utf-8"))
                with self.assertRaises(JWTInspectionError):
                    inspect_jwt(f"{HEADER_NONE}.{payload}.")

    def test_invalid_utf8_is_rejected(self) -> None:
        payload = b64(b'{"a":"\xff"}')
        with self.assertRaisesRegex(JWTInspectionError, "not valid UTF-8"):
            inspect_jwt(f"{HEADER_NONE}.{payload}.")

    def test_base64_valid_but_non_json_bytes_are_rejected(self) -> None:
        payload = b64(b"\xff\xfe")
        with self.assertRaises(JWTInspectionError):
            inspect_jwt(f"{HEADER_NONE}.{payload}.")


if __name__ == "__main__":
    unittest.main()
