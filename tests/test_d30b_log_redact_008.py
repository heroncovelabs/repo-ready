import json
import unittest

from repo_ready.d30b_log_redact_008 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Secret-looking values are assembled at run time so no literal token appears in source.
SK_KEY = "sk" + "-" + "a1B2c3D4e5F6g7H8"
GH_TOKEN = "gh" + "p_" + "0123456789abcdefABCDEF"
SLACK_TOKEN = "xox" + "b-" + "1" * 12
AWS_KEY = "AK" + "IA" + "ABCDEFGHIJKLMNOP"


class TestRedactTextBearer(unittest.TestCase):
    def test_bearer_token_is_replaced(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.def-ghi=="), f"Authorization: Bearer {REDACTED}")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer tok12345"), f"bearer {REDACTED}")

    def test_bearer_followed_by_short_word_is_kept(self) -> None:
        self.assertEqual(redact_text("bearer of bad news"), "bearer of bad news")

    def test_bearer_inside_identifier_is_kept(self) -> None:
        self.assertEqual(redact_text("nobearer xyz"), "nobearer xyz")


class TestRedactTextTokens(unittest.TestCase):
    def test_prefixed_tokens_are_replaced(self) -> None:
        for token in (SK_KEY, GH_TOKEN, SLACK_TOKEN, AWS_KEY):
            with self.subTest(token=token[:4]):
                self.assertEqual(redact_text(f"used {token} now"), f"used {REDACTED} now")

    def test_short_prefixed_string_is_kept(self) -> None:
        self.assertEqual(redact_text("sk-short"), "sk-short")

    def test_aws_key_needs_full_length(self) -> None:
        self.assertEqual(redact_text("AKIA123"), "AKIA123")


class TestRedactTextKeyValue(unittest.TestCase):
    def test_api_key_assignment_value_is_replaced(self) -> None:
        self.assertEqual(redact_text("api_key=abc123 next"), f"api_key={REDACTED} next")

    def test_colon_separator_and_spaces(self) -> None:
        self.assertEqual(redact_text("password : hunter2"), f"password : {REDACTED}")

    def test_quoted_value_keeps_quotes(self) -> None:
        self.assertEqual(redact_text('token="abc def"'), f'token="{REDACTED}"')
        self.assertEqual(redact_text("secret='x y'"), f"secret='{REDACTED}'")

    def test_x_api_key_header_style(self) -> None:
        self.assertEqual(redact_text("X-API-Key: zzz"), f"X-API-Key: {REDACTED}")

    def test_name_inside_longer_word_is_kept(self) -> None:
        self.assertEqual(redact_text("tokens=5 mypassword=ok"), "tokens=5 mypassword=ok")

    def test_key_without_separator_is_kept(self) -> None:
        self.assertEqual(redact_text("password reset done"), "password reset done")


class TestRedactTextEmail(unittest.TestCase):
    def test_email_is_replaced(self) -> None:
        self.assertEqual(redact_text("user jane.doe+x@example.org logged in"), f"user {REDACTED} logged in")

    def test_at_sign_without_domain_is_kept(self) -> None:
        self.assertEqual(redact_text("meet @ noon"), "meet @ noon")


class TestRedactTextEdges(unittest.TestCase):
    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_clean_text_unchanged(self) -> None:
        self.assertEqual(redact_text("GET /health 200"), "GET /health 200")

    def test_idempotent(self) -> None:
        once = redact_text(f"Bearer {SLACK_TOKEN} token=abc a@b.io")
        self.assertEqual(redact_text(once), once)

    def test_rejects_non_str(self) -> None:
        for bad in (None, b"Bearer x", 3, ["Bearer x"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_text(bad)

    def test_rejects_str_subclass(self) -> None:
        class Tagged(str):
            pass

        with self.assertRaises(TypeError):
            redact_text(Tagged("x"))


class TestRedactRecord(unittest.TestCase):
    def test_returns_result_with_sorted_keys_and_paths(self) -> None:
        result = redact_record({"b": f"Bearer {SLACK_TOKEN}", "a": "ok", "c": {"email": "x@y.io"}})
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(list(result.record), ["a", "b", "c"])
        self.assertEqual(result.redacted_paths, ("b", "c.email"))

    def test_secret_named_key_replaces_any_value(self) -> None:
        result = redact_record({"password": 1234, "api_key": True, "Authorization": ["x"], "clientSecret": {"a": 1}})
        self.assertEqual(result.record, {"Authorization": REDACTED, "api_key": REDACTED, "clientSecret": REDACTED, "password": REDACTED})
        self.assertEqual(result.redacted_paths, ("Authorization", "api_key", "clientSecret", "password"))

    def test_secret_key_with_none_is_kept(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertEqual(result.redacted_paths, ())

    def test_non_secret_key_containing_token_word_is_kept(self) -> None:
        result = redact_record({"tokens_used": 12, "token_count": 3})
        self.assertEqual(result.record, {"token_count": 3, "tokens_used": 12})
        self.assertEqual(result.redacted_paths, ())

    def test_nested_lists_and_paths(self) -> None:
        result = redact_record({"items": [{"msg": "a@b.io"}, "plain", ("Bearer abcdefgh",)]})
        self.assertEqual(result.record["items"][0], {"msg": REDACTED})
        self.assertEqual(result.record["items"][1], "plain")
        self.assertEqual(result.record["items"][2], [f"Bearer {REDACTED}"])
        self.assertEqual(result.redacted_paths, ("items[0].msg", "items[2][0]"))

    def test_scalars_pass_through(self) -> None:
        record = {"n": 10**30, "f": 1.5, "b": False, "z": None, "s": ""}
        self.assertEqual(redact_record(record).record, record)

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, redacted_paths=()))

    def test_input_not_mutated(self) -> None:
        source = {"password": "x", "nested": {"m": "a@b.io"}}
        redact_record(source)
        self.assertEqual(source, {"password": "x", "nested": {"m": "a@b.io"}})

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, [], "x", 1, ()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_record(bad)

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})

    def test_rejects_unsupported_value_types(self) -> None:
        for bad in (b"bytes", {1, 2}, object(), bytearray(b"x")):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_record({"v": bad})

    def test_rejects_non_finite_float(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record({"v": [bad]})

    def test_rejects_excessive_depth(self) -> None:
        nested: object = "leaf"
        for _ in range(MAX_DEPTH + 2):
            nested = {"k": nested}
        with self.assertRaises(LogRedactError):
            redact_record({"root": nested})

    def test_accepts_depth_at_limit(self) -> None:
        nested: object = "leaf"
        for _ in range(MAX_DEPTH - 1):
            nested = [nested]
        self.assertEqual(redact_record({"root": nested}).redacted_paths, ())


class TestRedactJsonLine(unittest.TestCase):
    def test_output_is_canonical_and_redacted(self) -> None:
        line = json.dumps({"z": 1, "msg": f"auth Bearer {SLACK_TOKEN}", "a": {"password": "p"}})
        self.assertEqual(
            redact_json_line(line),
            '{"a":{"password":"[REDACTED]"},"msg":"auth Bearer [REDACTED]","z":1}',
        )

    def test_equal_records_give_equal_output(self) -> None:
        first = redact_json_line('{"b":1,"a":2}')
        second = redact_json_line('{"a":2,"b":1}')
        self.assertEqual(first, second)

    def test_non_ascii_is_escaped(self) -> None:
        self.assertEqual(redact_json_line('{"m":"caf\u00e9"}'), '{"m":"caf\\u00e9"}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_malformed_json_raises(self) -> None:
        for bad in ("", "{", "not json", '{"a":}'):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_non_object_json_raises(self) -> None:
        for bad in ("[]", '"x"', "1", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_non_finite_number_raises(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v":1e999}')

    def test_oversized_integer_literal_raises_documented_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v":' + "1" * 5000 + "}")

    def test_rejects_non_str(self) -> None:
        for bad in (None, b"{}", 1, {}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)


if __name__ == "__main__":
    unittest.main()
