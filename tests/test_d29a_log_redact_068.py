import dataclasses
import unittest

from repo_ready.d29a_log_redact_068 import (
    MAX_DEPTH,
    REDACTED,
    REDACTED_EMAIL,
    RedactedRecord,
    redact_json_line,
    redact_json_lines,
    redact_record,
    redact_text,
)

TOKEN = "eyJ" + "a" * 20
KEY = "k" + "9" * 16


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_redacted_and_scheme_kept(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer " + TOKEN), "Authorization: Bearer " + REDACTED)

    def test_bearer_match_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer " + TOKEN), "bearer " + REDACTED)

    def test_bearer_word_without_following_value_is_untouched(self) -> None:
        self.assertEqual(redact_text("the bearer"), "the bearer")
        self.assertEqual(redact_text("bearer:"), "bearer:")

    def test_api_key_assignment_is_redacted(self) -> None:
        self.assertEqual(redact_text("api_key=" + KEY + " ok"), "api_key=" + REDACTED + " ok")

    def test_api_key_with_dash_and_quotes_is_redacted(self) -> None:
        self.assertEqual(redact_text('x-api-key: "' + KEY + '"'), 'x-api-key: "' + REDACTED + '"')

    def test_password_assignment_is_redacted(self) -> None:
        self.assertEqual(redact_text("password=hunter2&user=bob"), "password=" + REDACTED + "&user=bob")

    def test_non_secret_assignment_is_untouched(self) -> None:
        self.assertEqual(redact_text("status=200 retries=3"), "status=200 retries=3")

    def test_secret_name_inside_longer_word_is_not_an_assignment(self) -> None:
        self.assertEqual(redact_text("mypassword=abc"), "mypassword=abc")

    def test_url_credentials_keep_user_and_host(self) -> None:
        self.assertEqual(
            redact_text("connect https://svc:s3cret@db.example.org/x"),
            "connect https://svc:" + REDACTED + "@db.example.org/x",
        )

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail ann.lee+x@corp.example.com now"), "mail " + REDACTED_EMAIL + " now")

    def test_multiple_emails_are_all_redacted(self) -> None:
        self.assertEqual(redact_text("a@b.io,c@d.io"), REDACTED_EMAIL + "," + REDACTED_EMAIL)

    def test_empty_string_returns_empty_string(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("request finished in 12ms"), "request finished in 12ms")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text("Bearer " + TOKEN + " a@b.io password=pw")
        self.assertEqual(redact_text(once), once)

    def test_non_str_text_is_type_error(self) -> None:
        for bad in (None, b"Bearer x", 5, ["Bearer x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_returns_frozen_dataclass_with_data_and_count(self) -> None:
        result = redact_record({"msg": "ok"})
        self.assertIsInstance(result, RedactedRecord)
        self.assertEqual(result.data, {"msg": "ok"})
        self.assertEqual(result.redaction_count, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.redaction_count = 9  # type: ignore[misc]

    def test_empty_record_is_valid(self) -> None:
        self.assertEqual(redact_record({}), RedactedRecord(data={}, redaction_count=0))

    def test_secret_named_key_value_is_redacted(self) -> None:
        result = redact_record({"X-API-Key": KEY, "clientSecret": "abc", "access_token": TOKEN})
        self.assertEqual(result.data, {"X-API-Key": REDACTED, "clientSecret": REDACTED, "access_token": REDACTED})
        self.assertEqual(result.redaction_count, 3)

    def test_secret_key_with_none_value_stays_none(self) -> None:
        self.assertEqual(redact_record({"password": None}).data, {"password": None})

    def test_secret_key_with_int_or_bool_value_is_redacted(self) -> None:
        result = redact_record({"api_key": 12345, "secret": True})
        self.assertEqual(result.data, {"api_key": REDACTED, "secret": REDACTED})

    def test_secret_key_with_float_value_is_redacted(self) -> None:
        self.assertEqual(redact_record({"token": 1.5}).data, {"token": REDACTED})

    def test_non_secret_scalars_are_kept_with_type(self) -> None:
        result = redact_record({"n": 3, "f": 0.25, "b": False, "z": None})
        self.assertEqual(result.data, {"n": 3, "f": 0.25, "b": False, "z": None})
        self.assertIs(type(result.data["b"]), bool)
        self.assertEqual(result.redaction_count, 0)

    def test_string_values_are_redacted_inside_message(self) -> None:
        result = redact_record({"msg": "user a@b.io sent Bearer " + TOKEN})
        self.assertEqual(result.data, {"msg": "user " + REDACTED_EMAIL + " sent Bearer " + REDACTED})
        self.assertEqual(result.redaction_count, 2)

    def test_nested_mappings_and_lists_are_walked(self) -> None:
        record = {"req": {"headers": [{"authorization": "Bearer " + TOKEN}, "x@y.io"]}, "tuple": ("pw=abc",)}
        result = redact_record(record)
        self.assertEqual(
            result.data,
            {"req": {"headers": [{"authorization": REDACTED}, REDACTED_EMAIL]}, "tuple": ["pw=abc"]},
        )

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "pw", "nested": {"msg": "a@b.io"}}
        redact_record(record)
        self.assertEqual(record, {"password": "pw", "nested": {"msg": "a@b.io"}})

    def test_key_order_is_preserved(self) -> None:
        self.assertEqual(list(redact_record({"z": 1, "a": 2, "m": 3}).data), ["z", "a", "m"])

    def test_non_mapping_record_is_type_error(self) -> None:
        for bad in (None, [], "text", 3, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_is_type_error(self) -> None:
        for bad in ({1: "x"}, {None: "x"}, {(1, 2): "x"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_unsupported_value_type_is_type_error(self) -> None:
        for bad in ({"a": {1, 2}}, {"a": b"bytes"}, {"a": object()}, {"a": ["ok", {2}]}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_finite_float_is_value_error(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_record({"a": bad})

    def test_huge_int_is_accepted_without_float_conversion(self) -> None:
        big = 10**400
        self.assertEqual(redact_record({"n": big}).data, {"n": big})

    def test_huge_int_under_secret_key_is_redacted(self) -> None:
        self.assertEqual(redact_record({"token": 10**400}).data, {"token": REDACTED})

    def test_depth_at_limit_is_accepted(self) -> None:
        record: dict = {}
        cursor = record
        for _ in range(MAX_DEPTH - 2):
            cursor["n"] = {}
            cursor = cursor["n"]
        self.assertIn("n", redact_record(record).data)

    def test_depth_over_limit_is_value_error(self) -> None:
        record: dict = {}
        cursor = record
        for _ in range(MAX_DEPTH + 5):
            cursor["n"] = {}
            cursor = cursor["n"]
        with self.assertRaises(ValueError):
            redact_record(record)

    def test_cyclic_list_is_value_error(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(ValueError):
            redact_record({"a": cyclic})


class TestRedactJsonLine(unittest.TestCase):
    def test_output_has_sorted_keys_and_compact_separators(self) -> None:
        self.assertEqual(redact_json_line('{"b": 1, "a": {"y": 2, "x": 3}}'), '{"a":{"x":3,"y":2},"b":1}')

    def test_redacts_and_canonicalises(self) -> None:
        line = '{"msg":"mail a@b.io","password":"pw","level":"info"}'
        self.assertEqual(
            redact_json_line(line),
            '{"level":"info","msg":"mail ' + REDACTED_EMAIL + '","password":"' + REDACTED + '"}',
        )

    def test_non_ascii_is_kept(self) -> None:
        self.assertEqual(redact_json_line('{"msg":"héllo"}'), '{"msg":"héllo"}')

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_output_is_deterministic(self) -> None:
        line = '{"b":"x@y.io","a":"Bearer ' + TOKEN + '"}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))

    def test_malformed_json_is_value_error(self) -> None:
        for bad in ("", "   ", "{", '{"a":}', "not json"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_non_object_json_is_value_error(self) -> None:
        for bad in ("[]", '"text"', "3", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_nan_constant_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line('{"a": NaN}')
        with self.assertRaises(ValueError):
            redact_json_line('{"a": Infinity}')

    def test_too_deep_json_is_value_error(self) -> None:
        line = "[" * 100000 + "]" * 100000
        with self.assertRaises(ValueError):
            redact_json_line('{"a":' + line + "}")

    def test_non_str_line_is_type_error(self) -> None:
        for bad in (None, b"{}", 3, {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]


class TestRedactJsonLines(unittest.TestCase):
    def test_empty_sequence_gives_empty_list(self) -> None:
        self.assertEqual(redact_json_lines([]), [])

    def test_order_is_preserved(self) -> None:
        out = redact_json_lines(['{"n":2}', '{"n":1}', '{"n":3}'])
        self.assertEqual(out, ['{"n":2}', '{"n":1}', '{"n":3}'])

    def test_each_line_is_redacted(self) -> None:
        out = redact_json_lines(['{"password":"x"}', '{"msg":"a@b.io"}'])
        self.assertEqual(out, ['{"password":"' + REDACTED + '"}', '{"msg":"' + REDACTED_EMAIL + '"}'])

    def test_generator_input_is_accepted(self) -> None:
        self.assertEqual(redact_json_lines(x for x in ['{"a":1}']), ['{"a":1}'])

    def test_single_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_lines('{"a":1}')  # type: ignore[arg-type]

    def test_non_iterable_is_type_error(self) -> None:
        for bad in (None, 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_lines(bad)  # type: ignore[arg-type]

    def test_non_str_item_is_type_error_with_position(self) -> None:
        with self.assertRaisesRegex(TypeError, "line 2"):
            redact_json_lines(['{"a":1}', None])  # type: ignore[list-item]

    def test_bad_json_line_is_value_error_with_position(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            redact_json_lines(['{"a":1}', "{oops"])


if __name__ == "__main__":
    unittest.main()
