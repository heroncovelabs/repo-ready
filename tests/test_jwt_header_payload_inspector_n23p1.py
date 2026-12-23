import base64
import unittest

from repo_ready.jwt_header_payload_inspector_n23p1 import JwtFormatError, inspect_jwt


def _encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


HEADER = _encode(b'{"alg":"HS256","typ":"JWT"}')
PAYLOAD = _encode(b'{"sub":"123"}')


class TestInspectJwt(unittest.TestCase):
    def assert_rejected(self, token: str, message: str) -> None:
        with self.assertRaisesRegex(JwtFormatError, message):
            inspect_jwt(token)

    def test_decodes_header_and_payload_without_verifying(self) -> None:
        self.assertEqual(
            inspect_jwt(f"{HEADER}.{PAYLOAD}.c2ln"),
            {
                "header": {"alg": "HS256", "typ": "JWT"},
                "payload": {"sub": "123"},
                "signature_present": True,
                "signature_verified": False,
            },
        )

    def test_empty_signature_is_allowed(self) -> None:
        result = inspect_jwt(f"{HEADER}.{PAYLOAD}.")
        self.assertFalse(result["signature_present"])
        self.assertFalse(result["signature_verified"])

    def test_claims_are_not_evaluated(self) -> None:
        payload = _encode(b'{"exp":0,"n":{"list":[1,2.5,null,true]},"u":"\xc3\xa9"}')
        self.assertEqual(
            inspect_jwt(f"{HEADER}.{payload}.")["payload"],
            {"exp": 0, "n": {"list": [1, 2.5, None, True]}, "u": "\u00e9"},
        )

    def test_url_safe_alphabet(self) -> None:
        payload = _encode('{"a":">>>???"}'.encode())
        self.assertIn("-", payload)
        self.assertIn("_", payload)
        self.assertEqual(inspect_jwt(f"{HEADER}.{payload}.")["payload"], {"a": ">>>???"})

    def test_non_string_token(self) -> None:
        for token in (None, b"a.b.c", 1):
            with self.subTest(token=token), self.assertRaises(TypeError):
                inspect_jwt(token)

    def test_segment_count(self) -> None:
        for token in ("", HEADER, f"{HEADER}.{PAYLOAD}", f"{HEADER}.{PAYLOAD}...", "a.b.c.d"):
            with self.subTest(token=token):
                self.assert_rejected(token, "expected 3 segments")

    def test_empty_header_or_payload(self) -> None:
        self.assert_rejected(f".{PAYLOAD}.", "header: segment is empty")
        self.assert_rejected(f"{HEADER}..", "payload: segment is empty")

    def test_invalid_characters_in_any_segment(self) -> None:
        for bad in ("=", "==", "+", "/", " ", "\n", "\u00e9"):
            tokens = {
                "header": f"{HEADER}{bad}.{PAYLOAD}.",
                "payload": f"{HEADER}.{PAYLOAD}{bad}.",
                "signature": f"{HEADER}.{PAYLOAD}.c2ln{bad}",
            }
            for name, token in tokens.items():
                with self.subTest(name=name, bad=bad):
                    self.assert_rejected(token, f"{name}: invalid base64url character")

    def test_impossible_length(self) -> None:
        self.assert_rejected(f"{HEADER}.{PAYLOAD}.c2lnA", "signature: invalid base64url length")
        self.assert_rejected(f"A.{PAYLOAD}.", "header: invalid base64url length")

    def test_non_canonical_trailing_bits(self) -> None:
        # "e30" is the canonical form of "{}"; "e31" decodes to the same bytes.
        self.assertEqual(inspect_jwt("e30.e30.")["header"], {})
        self.assert_rejected("e31.e30.", "header: non-canonical")
        self.assert_rejected("e30.e31.", "payload: non-canonical")
        self.assert_rejected("e30.e30.AB", "signature: non-canonical")

    def test_json_must_be_an_object(self) -> None:
        for raw in (b"[]", b'"text"', b"1", b"true", b"null"):
            with self.subTest(raw=raw):
                self.assert_rejected(f"{_encode(raw)}.{PAYLOAD}.", "header: .*not an object")
                self.assert_rejected(f"{HEADER}.{_encode(raw)}.", "payload: .*not an object")

    def test_rejects_bad_json(self) -> None:
        cases = {
            b"{": "invalid or unparseable",
            b"{}{}": "invalid or unparseable",
            b"\xef\xbb\xbf{}": "invalid or unparseable",
            b'{"a":"\xff"}': "invalid UTF-8",
            b'{"a":1,"a":2}': "duplicate member",
            b'{"o":{"a":1,"\\u0061":2}}': "duplicate member",
            b'{"a":NaN}': "non-standard",
            b'{"a":-Infinity}': "non-standard",
            b'{"a":1e999}': "out of range",
            b'{"a":' + b"1" * 5000 + b"}": "invalid or unparseable",
            b'{"a":' + b"[" * 100_000 + b"]" * 100_000 + b"}": "invalid or unparseable",
        }
        for raw, message in cases.items():
            with self.subTest(raw=raw[:30]):
                self.assert_rejected(f"{HEADER}.{_encode(raw)}.", f"payload: .*{message}")

    def test_error_does_not_echo_token(self) -> None:
        secret = _encode(b'{"password":1,"password":2}')
        with self.assertRaises(JwtFormatError) as caught:
            inspect_jwt(f"{HEADER}.{secret}.")
        self.assertNotIn("password", str(caught.exception))
        self.assertNotIn(secret, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
