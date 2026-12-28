import json
import unittest

from repo_ready.d28f_log_redact_008 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

AWS_KEY = "AKIA" + "IOSFODNN7EXAMPLE"
GH_TOKEN = "ghp_" + "a1b2c3d4e5f6g7h8"
SK_TOKEN = "sk-" + "abcdefgh12345678"
SLACK_TOKEN = "xoxb-" + "1" * 12


class TestRedactTextHappyPaths(unittest.TestCase):
    def test_bearer_token_is_redacted(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.def-ghi_123"), f"Authorization: Bearer {REDACTED}")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer XYZ123"), f"Bearer {REDACTED}")

    def test_key_value_api_key_is_redacted(self) -> None:
        self.assertEqual(redact_text("api_key=abc123 rest"), f"api_key={REDACTED} rest")

    def test_key_value_colon_form_is_redacted(self) -> None:
        self.assertEqual(redact_text("password: hunter2"), f"password: {REDACTED}")

    def test_quoted_value_with_spaces_is_fully_redacted(self) -> None:
        self.assertEqual(redact_text('secret="two words"'), f"secret={REDACTED}")

    def test_json_style_quoted_key_is_redacted(self) -> None:
        self.assertEqual(redact_text('{"token": "abc"}'), f'{{"token": {REDACTED}}}')

    def test_url_credentials_keep_user_and_redact_password(self) -> None:
        self.assertEqual(
            redact_text("connect https://alice:s3cr3t@db.example.com/x"),
            f"connect https://alice:{REDACTED}@db.example.com/x",
        )

    def test_known_token_shapes_are_redacted(self) -> None:
        for token in (AWS_KEY, GH_TOKEN, SK_TOKEN, SLACK_TOKEN):
            with self.subTest(token=token[:4]):
                self.assertEqual(redact_text(f"id {token} end"), f"id {REDACTED} end")

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("user jane.doe+x@mail.example.org logged in"), f"user {REDACTED} logged in")

    def test_multiple_secrets_in_one_string(self) -> None:
        text = f"Bearer tok123456 mail a@b.co key={SK_TOKEN}"
        self.assertEqual(redact_text(text), f"Bearer {REDACTED} mail {REDACTED} key={REDACTED}")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"Bearer abc123456 a@b.co {GH_TOKEN}")
        self.assertEqual(redact_text(once), once)


class TestRedactTextEdgeCases(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("request completed in 12ms"), "request completed in 12ms")

    def test_token_count_key_is_not_treated_as_secret(self) -> None:
        self.assertEqual(redact_text("token_count=5"), "token_count=5")

    def test_bearer_word_without_token_is_unchanged(self) -> None:
        self.assertEqual(redact_text("bearer"), "bearer")

    def test_short_unknown_prefix_is_not_a_token_shape(self) -> None:
        self.assertEqual(redact_text("sk-short"), "sk-short")

    def test_invalid_text_type_raises_type_error(self) -> None:
        for bad in (None, b"Bearer abc", 5, ["Bearer x"]):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_text(bad)


class TestRedactRecord(unittest.TestCase):
    def test_strings_are_redacted_and_paths_reported(self) -> None:
        record = {"msg": "ok a@b.co", "req": {"headers": ["Bearer abc123456"]}, "n": 3}
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(
            result.record,
            {"msg": f"ok {REDACTED}", "req": {"headers": [f"Bearer {REDACTED}"]}, "n": 3},
        )
        self.assertEqual(result.paths, ("/msg", "/req/headers/0"))
        self.assertEqual(result.count, 2)

    def test_secret_named_key_value_is_replaced_whole(self) -> None:
        result = redact_record({"apiKey": "plain", "clientSecret": 12345, "user": "bob"})
        self.assertEqual(result.record, {"apiKey": REDACTED, "clientSecret": REDACTED, "user": "bob"})
        self.assertEqual(result.paths, ("/apiKey", "/clientSecret"))

    def test_secret_key_with_none_value_is_kept(self) -> None:
        result = redact_record({"password": None})
        self.assertEqual(result.record, {"password": None})
        self.assertEqual(result.paths, ())

    def test_secret_key_with_nested_value_is_replaced_whole(self) -> None:
        result = redact_record({"credentials": {"user": "x", "pass": "y"}})
        self.assertEqual(result.record, {"credentials": REDACTED})

    def test_secret_key_matching_is_case_and_separator_insensitive(self) -> None:
        result = redact_record({"X-API-KEY": "a", "Access_Token": "b", "auth": "c"})
        self.assertEqual(result.record, {"X-API-KEY": REDACTED, "Access_Token": REDACTED, "auth": REDACTED})

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, paths=()))
        self.assertEqual(result.count, 0)

    def test_clean_record_has_no_paths(self) -> None:
        record = {"level": "info", "items": [1, 2.5, True, None, "x"]}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.paths, ())

    def test_key_order_is_preserved(self) -> None:
        result = redact_record({"z": 1, "a": "Bearer abc123456", "m": 2})
        self.assertEqual(list(result.record), ["z", "a", "m"])

    def test_paths_are_sorted_regardless_of_insertion_order(self) -> None:
        result = redact_record({"b": "a@b.co", "a": {"z": "a@b.co", "c": "a@b.co"}})
        self.assertEqual(result.paths, ("/a/c", "/a/z", "/b"))

    def test_pointer_escapes_slash_and_tilde(self) -> None:
        result = redact_record({"a/b": {"c~d": "a@b.co"}})
        self.assertEqual(result.paths, ("/a~1b/c~0d",))

    def test_input_is_not_mutated(self) -> None:
        record = {"msg": "a@b.co", "list": ["Bearer abc123456"]}
        redact_record(record)
        self.assertEqual(record, {"msg": "a@b.co", "list": ["Bearer abc123456"]})

    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in (None, [], "x", 1, ("a", 1)):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record(bad)

    def test_non_string_key_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({1: "x"})

    def test_unsupported_value_type_raises_log_redact_error(self) -> None:
        for bad in ({"a": {1, 2}}, {"a": b"bytes"}, {"a": object()}, {"a": ("tuple",)}):
            with self.subTest(bad=repr(bad)[:20]):
                with self.assertRaises(LogRedactError):
                    redact_record(bad)

    def test_non_finite_float_raises_log_redact_error(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record({"v": bad})

    def test_large_integer_is_accepted(self) -> None:
        big = 10**400
        self.assertEqual(redact_record({"v": big}).record, {"v": big})

    def test_depth_at_limit_is_accepted(self) -> None:
        nested: object = "ok"
        for _ in range(MAX_DEPTH - 1):  # root mapping is depth 0, "ok" lands at MAX_DEPTH
            nested = [nested]
        redact_record({"root": nested})

    def test_depth_over_limit_raises_log_redact_error(self) -> None:
        nested: object = "ok"
        for _ in range(MAX_DEPTH):  # "ok" lands at MAX_DEPTH + 1
            nested = [nested]
        with self.assertRaises(LogRedactError):
            redact_record({"root": nested})

    def test_cyclic_structure_raises_log_redact_error(self) -> None:
        cyc: list[object] = []
        cyc.append(cyc)
        with self.assertRaises(LogRedactError):
            redact_record({"root": cyc})


class TestRedactJsonLine(unittest.TestCase):
    def test_redacts_and_reserialises_on_one_line(self) -> None:
        line = json.dumps({"msg": "hi a@b.co", "password": "p", "n": 1}, separators=(", ", ": "))
        out = redact_json_line(line)
        self.assertEqual(out, f'{{"msg":"hi {REDACTED}","password":"{REDACTED}","n":1}}')
        self.assertNotIn("\n", out)

    def test_non_ascii_is_kept(self) -> None:
        self.assertEqual(redact_json_line('{"msg":"héllo"}'), '{"msg":"héllo"}')

    def test_output_is_deterministic(self) -> None:
        line = '{"b":"Bearer abc123456","a":{"z":"x@y.co"}}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))

    def test_malformed_json_raises_log_redact_error(self) -> None:
        for bad in ("", "{", "not json", '{"a":}'):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_non_object_json_raises_log_redact_error(self) -> None:
        for bad in ("[]", '"text"', "42", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_nan_literal_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v":NaN}')

    def test_deeply_nested_json_raises_log_redact_error(self) -> None:
        line = "[" * 100000 + "]" * 100000
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a":' + line + "}")

    def test_invalid_line_type_raises_type_error(self) -> None:
        for bad in (None, b"{}", {"a": 1}):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)

    def test_error_class_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


if __name__ == "__main__":
    unittest.main()
