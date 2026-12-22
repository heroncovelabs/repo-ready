import base64
import json
import unittest

from repo_ready.jwt_header_payload_inspector import (
    JwtInspection,
    JwtInspectionError,
    decode_base64url_segment,
    decode_json_object_segment,
    inspect_jwt,
)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _seg(obj: object) -> str:
    return _b64(json.dumps(obj, separators=(",", ":")).encode("utf-8"))


HEADER = {"alg": "HS256", "typ": "JWT"}
PAYLOAD = {"sub": "1234567890", "name": "Jane Doe", "iat": 1516239022}
SIGNATURE = _b64(b"not-a-real-signature")
TOKEN = f"{_seg(HEADER)}.{_seg(PAYLOAD)}.{SIGNATURE}"


class TestDecodeBase64urlSegment(unittest.TestCase):
    def test_decodes_all_remainder_lengths(self) -> None:
        for raw in (b"", b"a", b"ab", b"abc", b"abcd"):
            with self.subTest(raw=raw):
                self.assertEqual(decode_base64url_segment(_b64(raw)), raw)

    def test_decodes_urlsafe_alphabet(self) -> None:
        raw = bytes([0xFB, 0xFF, 0xBF])
        self.assertEqual(_b64(raw), "-_-_")
        self.assertEqual(decode_base64url_segment("-_-_"), raw)

    def test_rejects_padding(self) -> None:
        with self.assertRaisesRegex(JwtInspectionError, "header must not contain base64 padding"):
            decode_base64url_segment("YQ==", "header")

    def test_rejects_standard_base64_characters(self) -> None:
        for segment in ("+/+/", "ab/c", "ab+c"):
            with self.subTest(segment=segment):
                with self.assertRaisesRegex(JwtInspectionError, "non-base64url characters"):
                    decode_base64url_segment(segment)

    def test_rejects_whitespace_and_non_ascii(self) -> None:
        for segment in (" YQ", "YQ ", "Y Q", "YQ\n", "YQé"):
            with self.subTest(segment=segment):
                with self.assertRaisesRegex(JwtInspectionError, "non-base64url characters"):
                    decode_base64url_segment(segment)

    def test_rejects_impossible_length(self) -> None:
        for segment in ("Y", "YWJjZ"):
            with self.subTest(segment=segment):
                with self.assertRaisesRegex(JwtInspectionError, "invalid base64url length"):
                    decode_base64url_segment(segment)

    def test_rejects_non_canonical_trailing_bits(self) -> None:
        for segment in ("YR", "YWJ"):
            with self.subTest(segment=segment):
                with self.assertRaisesRegex(JwtInspectionError, "not canonical"):
                    decode_base64url_segment(segment)

    def test_rejects_non_str(self) -> None:
        with self.assertRaisesRegex(TypeError, "segment must be a str, got bytes"):
            decode_base64url_segment(b"YQ")  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(JwtInspectionError, ValueError))


class TestDecodeJsonObjectSegment(unittest.TestCase):
    def test_decodes_object(self) -> None:
        self.assertEqual(decode_json_object_segment(_seg(HEADER)), HEADER)

    def test_decodes_empty_object_and_unicode(self) -> None:
        self.assertEqual(decode_json_object_segment(_seg({})), {})
        self.assertEqual(decode_json_object_segment(_seg({"name": "Zoë ✓"})), {"name": "Zoë ✓"})

    def test_rejects_empty_segment(self) -> None:
        with self.assertRaisesRegex(JwtInspectionError, "payload must not be empty"):
            decode_json_object_segment("", "payload")

    def test_rejects_non_object_json(self) -> None:
        cases = {"list": [1], "str": "x", "int": 1, "float": 1.5, "bool": True, "NoneType": None}
        for type_name, value in cases.items():
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    JwtInspectionError, f"header must be a JSON object, got {type_name}"
                ):
                    decode_json_object_segment(_seg(value), "header")

    def test_rejects_invalid_json(self) -> None:
        for text in (b"{", b"{'a': 1}", b"not json", b"{} {}", b"   "):
            with self.subTest(text=text):
                with self.assertRaisesRegex(JwtInspectionError, "payload is not valid JSON"):
                    decode_json_object_segment(_b64(text), "payload")

    def test_rejects_invalid_utf8(self) -> None:
        with self.assertRaisesRegex(JwtInspectionError, "header is not valid UTF-8"):
            decode_json_object_segment(_b64(b'{"a":"\xff"}'), "header")

    def test_rejects_duplicate_keys(self) -> None:
        with self.assertRaisesRegex(JwtInspectionError, "header: duplicate JSON member name 'alg'"):
            decode_json_object_segment(_b64(b'{"alg":"none","alg":"HS256"}'), "header")

    def test_rejects_nested_duplicate_keys(self) -> None:
        with self.assertRaisesRegex(JwtInspectionError, "duplicate JSON member name 'x'"):
            decode_json_object_segment(_b64(b'{"a":{"x":1,"x":2}}'))

    def test_rejects_non_standard_constants(self) -> None:
        for literal in (b"NaN", b"Infinity", b"-Infinity"):
            with self.subTest(literal=literal):
                with self.assertRaisesRegex(JwtInspectionError, "non-standard JSON constant"):
                    decode_json_object_segment(_b64(b'{"exp":' + literal + b"}"), "payload")

    def test_rejects_deeply_nested_json(self) -> None:
        text = b'{"a":' * 100_000 + b"1" + b"}" * 100_000
        with self.assertRaisesRegex(JwtInspectionError, "is not valid JSON"):
            decode_json_object_segment(_b64(text))


class TestInspectJwt(unittest.TestCase):
    def test_happy_path(self) -> None:
        result = inspect_jwt(TOKEN)
        self.assertIsInstance(result, JwtInspection)
        self.assertEqual(result.header, HEADER)
        self.assertEqual(result.payload, PAYLOAD)
        self.assertEqual(result.signature, SIGNATURE)

    def test_unsecured_token_with_empty_signature(self) -> None:
        token = f"{_seg({'alg': 'none'})}.{_seg({'sub': 'x'})}."
        result = inspect_jwt(token)
        self.assertEqual(result.header, {"alg": "none"})
        self.assertEqual(result.signature, "")

    def test_to_dict_and_to_json_are_deterministic(self) -> None:
        result = inspect_jwt(TOKEN)
        self.assertEqual(
            result.to_dict(),
            {"header": HEADER, "payload": PAYLOAD, "signature": SIGNATURE, "verified": False},
        )
        reordered = f"{_seg({'typ': 'JWT', 'alg': 'HS256'})}.{_seg(PAYLOAD)}.{SIGNATURE}"
        self.assertEqual(inspect_jwt(reordered).to_json(), result.to_json())
        self.assertEqual(
            result.to_json(),
            '{"header":{"alg":"HS256","typ":"JWT"},'
            '"payload":{"iat":1516239022,"name":"Jane Doe","sub":"1234567890"},'
            f'"signature":"{SIGNATURE}","verified":false}}',
        )

    def test_repeated_calls_are_equal(self) -> None:
        self.assertEqual(inspect_jwt(TOKEN), inspect_jwt(TOKEN))

    def test_rejects_wrong_segment_count(self) -> None:
        for token, count in (("", 1), ("abc", 1), ("a.b", 2), (TOKEN + ".x", 4), ("....", 5)):
            with self.subTest(token=token):
                with self.assertRaisesRegex(
                    JwtInspectionError, f"exactly 3 segments, got {count}"
                ):
                    inspect_jwt(token)

    def test_rejects_empty_header_or_payload(self) -> None:
        with self.assertRaisesRegex(JwtInspectionError, "header must not be empty"):
            inspect_jwt(f".{_seg(PAYLOAD)}.{SIGNATURE}")
        with self.assertRaisesRegex(JwtInspectionError, "payload must not be empty"):
            inspect_jwt(f"{_seg(HEADER)}..{SIGNATURE}")

    def test_reports_header_errors_before_payload(self) -> None:
        with self.assertRaisesRegex(JwtInspectionError, "^header"):
            inspect_jwt("YQ==.YQ==.")

    def test_rejects_padded_payload(self) -> None:
        payload = base64.urlsafe_b64encode(b'{"a":1}').decode("ascii")
        self.assertTrue(payload.endswith("="))
        with self.assertRaisesRegex(JwtInspectionError, "payload must not contain base64 padding"):
            inspect_jwt(f"{_seg(HEADER)}.{payload}.{SIGNATURE}")

    def test_rejects_non_object_payload(self) -> None:
        with self.assertRaisesRegex(JwtInspectionError, "payload must be a JSON object, got list"):
            inspect_jwt(f"{_seg(HEADER)}.{_seg([1, 2])}.{SIGNATURE}")

    def test_rejects_invalid_signature_segment(self) -> None:
        for signature, message in (
            ("ab+c", "contains non-base64url characters"),
            ("YQ==", "must not contain base64 padding"),
            ("Y", "has an invalid base64url length"),
            ("YR", "is not canonical"),
        ):
            with self.subTest(signature=signature):
                with self.assertRaisesRegex(JwtInspectionError, f"signature {message}"):
                    inspect_jwt(f"{_seg(HEADER)}.{_seg(PAYLOAD)}.{signature}")

    def test_rejects_surrounding_whitespace(self) -> None:
        with self.assertRaisesRegex(JwtInspectionError, "header contains non-base64url"):
            inspect_jwt(" " + TOKEN)
        with self.assertRaisesRegex(JwtInspectionError, "signature contains non-base64url"):
            inspect_jwt(TOKEN + "\n")

    def test_rejects_non_str_token(self) -> None:
        for token in (None, b"a.b.c", 123):
            with self.subTest(token=token):
                with self.assertRaisesRegex(TypeError, "token must be a str"):
                    inspect_jwt(token)  # type: ignore[arg-type]

    def test_result_is_frozen(self) -> None:
        result = inspect_jwt(TOKEN)
        with self.assertRaises(AttributeError):
            result.signature = "x"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
