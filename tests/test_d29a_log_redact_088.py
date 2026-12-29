import json
import unittest

from repo_ready.d29a_log_redact_088 import (
    MAX_DEPTH,
    REDACTED,
    REDACTED_API_KEY,
    REDACTED_EMAIL,
    LogRedactError,
    RedactedRecord,
    TextRedaction,
    redact_json_line,
    redact_log_record,
    redact_text,
)

# Credential-shaped literals are assembled at run time so no full token sits in the source.
BEARER = "Bearer " + "abc" + "DEF" + "123._~+/" + "=="
SK_KEY = "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0"
API_KEY_VALUE = "k" + "3y" + "V4lue" + "99"
PASSWORD = "hun" + "ter2"


class TestRedactTextBearer(unittest.TestCase):
    def test_bearer_token_is_replaced(self) -> None:
        result = redact_text("Authorization sent: " + BEARER)
        self.assertEqual(result, TextRedaction(text="Authorization sent: Bearer " + REDACTED, substitutions=1))

    def test_bearer_match_is_case_insensitive(self) -> None:
        result = redact_text("bearer " + "x" * 12)
        self.assertEqual(result.text, "Bearer " + REDACTED)
        self.assertEqual(result.substitutions, 1)

    def test_bearer_word_without_token_is_kept(self) -> None:
        self.assertEqual(redact_text("Bearer"), TextRedaction(text="Bearer", substitutions=0))

    def test_bearer_inside_word_is_not_matched(self) -> None:
        self.assertEqual(redact_text("xBearer abc123").substitutions, 0)


class TestRedactTextApiKeys(unittest.TestCase):
    def test_key_value_pair_keeps_name_and_redacts_value(self) -> None:
        result = redact_text("api_key=" + API_KEY_VALUE + " ok")
        self.assertEqual(result.text, "api_key=" + REDACTED + " ok")
        self.assertEqual(result.substitutions, 1)

    def test_key_value_pair_with_colon_and_quotes(self) -> None:
        result = redact_text('{"x-api-key": "' + API_KEY_VALUE + '"}')
        self.assertEqual(result.text, '{"x-api-key": "' + REDACTED + '"}')

    def test_access_token_and_password_pairs(self) -> None:
        result = redact_text("access_token: abc123 password=" + PASSWORD)
        self.assertEqual(result.text, "access_token: " + REDACTED + " password=" + REDACTED)
        self.assertEqual(result.substitutions, 2)

    def test_key_word_without_separator_is_kept(self) -> None:
        self.assertEqual(redact_text("tokens are fine").substitutions, 0)

    def test_sk_prefixed_key_is_replaced(self) -> None:
        result = redact_text("key " + SK_KEY + " used")
        self.assertEqual(result, TextRedaction(text="key " + REDACTED_API_KEY + " used", substitutions=1))

    def test_short_sk_word_is_kept(self) -> None:
        self.assertEqual(redact_text("sk" + "-short").substitutions, 0)


class TestRedactTextCredentialsAndEmail(unittest.TestCase):
    def test_url_credentials_password_is_replaced(self) -> None:
        result = redact_text("https://bob:" + PASSWORD + "@example.com/x")
        self.assertEqual(result.text, "https://bob:" + REDACTED + "@example.com/x")
        self.assertEqual(result.substitutions, 1)

    def test_url_without_password_is_kept(self) -> None:
        self.assertEqual(redact_text("https://example.com/a@b").substitutions, 0)

    def test_email_is_replaced(self) -> None:
        result = redact_text("contact jane.doe+ops@mail.example.org now")
        self.assertEqual(result, TextRedaction(text="contact " + REDACTED_EMAIL + " now", substitutions=1))

    def test_at_sign_without_domain_is_kept(self) -> None:
        self.assertEqual(redact_text("user@localhost").substitutions, 0)

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("hello world"), TextRedaction(text="hello world", substitutions=0))

    def test_empty_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), TextRedaction(text="", substitutions=0))

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(BEARER + " " + SK_KEY + " a@b.co password=" + PASSWORD)
        twice = redact_text(once.text)
        self.assertEqual(twice.text, once.text)
        self.assertEqual(twice.substitutions, 0)


class TestRedactTextValidation(unittest.TestCase):
    def test_non_str_text_raises_type_error(self) -> None:
        for bad in (None, b"bearer", 1, ["x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]

    def test_lone_surrogate_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text("bad \ud800 text")


class TestRedactLogRecord(unittest.TestCase):
    def test_empty_record_gives_empty_result(self) -> None:
        self.assertEqual(redact_log_record({}), RedactedRecord(record={}, redactions=0))

    def test_secret_named_keys_are_replaced_whatever_the_type(self) -> None:
        record = {"password": PASSWORD, "token": 12345, "authorization": {"scheme": "x"}, "api_key": None}
        result = redact_log_record(record)
        self.assertEqual(
            result.record,
            {"api_key": REDACTED, "authorization": REDACTED, "password": REDACTED, "token": REDACTED},
        )
        self.assertEqual(result.redactions, 4)

    def test_secret_key_names_are_normalised(self) -> None:
        result = redact_log_record({"Client-Secret": "a", "db_PASSWORD": "b", "X_API_KEY": "c", "user": "d"})
        self.assertEqual(result.record["Client-Secret"], REDACTED)
        self.assertEqual(result.record["db_PASSWORD"], REDACTED)
        self.assertEqual(result.record["X_API_KEY"], REDACTED)
        self.assertEqual(result.record["user"], "d")

    def test_string_values_are_scanned(self) -> None:
        result = redact_log_record({"msg": "sent " + BEARER + " to a@b.example.com", "n": 3})
        self.assertEqual(result.record, {"msg": "sent Bearer " + REDACTED + " to " + REDACTED_EMAIL, "n": 3})
        self.assertEqual(result.redactions, 2)

    def test_nested_objects_and_lists_are_walked(self) -> None:
        record = {"req": {"headers": [{"auth": "x"}, "Bearer " + "y" * 10], "ok": True}, "items": (1, 2.5, None)}
        result = redact_log_record(record)
        self.assertEqual(
            result.record,
            {
                "items": [1, 2.5, None],
                "req": {"headers": [{"auth": REDACTED}, "Bearer " + REDACTED], "ok": True},
            },
        )
        self.assertEqual(result.redactions, 2)

    def test_output_keys_are_sorted(self) -> None:
        result = redact_log_record({"b": 1, "a": {"d": 1, "c": 2}})
        self.assertEqual(list(result.record), ["a", "b"])
        self.assertEqual(list(result.record["a"]), ["c", "d"])

    def test_input_is_not_modified(self) -> None:
        record = {"password": PASSWORD, "nested": {"msg": "a@b.example.com"}}
        redact_log_record(record)
        self.assertEqual(record, {"password": PASSWORD, "nested": {"msg": "a@b.example.com"}})

    def test_scalars_pass_through_unchanged(self) -> None:
        record = {"a": 0, "b": False, "c": -(10**30), "d": 1.5, "e": "", "f": None}
        self.assertEqual(redact_log_record(record).record, record)

    def test_redaction_is_deterministic(self) -> None:
        record = {"z": "a@b.example.com", "a": BEARER, "m": {"k": PASSWORD}}
        self.assertEqual(redact_log_record(record), redact_log_record(dict(reversed(list(record.items())))))

    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in ([], "x", None, 0, [("a", 1)]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_log_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_log_record({1: "x"})  # type: ignore[dict-item]

    def test_non_str_key_in_nested_object_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_log_record({"a": {(1, 2): "x"}})  # type: ignore[dict-item]

    def test_unsupported_value_type_raises_type_error(self) -> None:
        for bad in (b"bytes", {1, 2}, object(), 1 + 2j):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_log_record({"v": bad})  # type: ignore[dict-item]

    def test_non_finite_float_raises_log_redact_error(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_log_record({"v": bad})

    def test_huge_int_is_accepted_without_conversion(self) -> None:
        big = 10**400
        self.assertEqual(redact_log_record({"v": big}).record, {"v": big})

    def test_lone_surrogate_in_key_or_value_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_log_record({"bad\ud800": "x"})
        with self.assertRaises(LogRedactError):
            redact_log_record({"v": "bad\ud800"})

    def test_nesting_at_limit_is_accepted(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 2):
            node["n"] = {}
            node = node["n"]
        self.assertEqual(len(redact_log_record(record).record), 1)

    def test_nesting_beyond_limit_raises_log_redact_error(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(LogRedactError):
            redact_log_record({"v": value})


class TestRedactJsonLine(unittest.TestCase):
    def test_object_line_is_redacted_and_canonical(self) -> None:
        line = json.dumps({"z": 1, "auth": BEARER, "msg": "mail a@b.example.com"})
        out = redact_json_line(line)
        self.assertEqual(
            out,
            '{"auth":"[REDACTED]","msg":"mail [REDACTED_EMAIL]","z":1}',
        )

    def test_output_is_stable_for_equal_input(self) -> None:
        line = '{"b": 2, "a": "x"}'
        self.assertEqual(redact_json_line(line), redact_json_line(redact_json_line(line)))

    def test_unicode_is_kept_unescaped(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "héllo"}'), '{"msg":"héllo"}')

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_non_str_line_raises_type_error(self) -> None:
        for bad in (None, b"{}", 3, {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]

    def test_invalid_json_raises_log_redact_error(self) -> None:
        for bad in ("", "{", "not json", '{"a": 1} trailing'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_object_json_raises_log_redact_error(self) -> None:
        for bad in ("[]", '"text"', "12", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_nan_constant_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": NaN}')

    def test_infinity_constant_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": Infinity}')

    def test_oversized_number_literal_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": ' + "1" * 5000 + "}")

    def test_deep_nesting_raises_log_redact_error(self) -> None:
        line = '{"v": ' + "[" * (MAX_DEPTH + 5) + "]" * (MAX_DEPTH + 5) + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)


if __name__ == "__main__":
    unittest.main()
