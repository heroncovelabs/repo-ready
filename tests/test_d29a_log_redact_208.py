import json
import math
import unittest

from repo_ready.d29a_log_redact_208 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactionError,
    RedactionResult,
    redact_json_line,
    redact_log_records,
    redact_record,
    redact_text,
)

FAKE_AWS = "AKIA" + "Z" * 16
FAKE_GH = "ghp_" + "a" * 36
FAKE_SLACK = "xoxb-" + "1" * 12
FAKE_SK = "sk-" + "b" * 24


class TestRedactTextHappyPaths(unittest.TestCase):
    def test_bearer_token_keeps_scheme_and_redacts_value(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abcdefgh12345678"), f"Authorization: Bearer {REDACTED}")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abcdefgh12345678"), f"bearer {REDACTED}")

    def test_api_key_assignment_keeps_key_name(self) -> None:
        self.assertEqual(redact_text("api_key=abc123XYZ99"), f"api_key={REDACTED}")

    def test_api_key_with_colon_and_quotes(self) -> None:
        self.assertEqual(redact_text('"x-api-key": "k3y-value-99"'), f'"x-api-key": "{REDACTED}"')

    def test_password_assignment_is_redacted(self) -> None:
        self.assertEqual(redact_text("password=hunter22 user=bob"), f"password={REDACTED} user=bob")

    def test_aws_access_key_id_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"id={FAKE_AWS}"), f"id={REDACTED}")

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"git {FAKE_GH} push"), f"git {REDACTED} push")

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(FAKE_SLACK), REDACTED)

    def test_sk_style_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"key {FAKE_SK}."), f"key {REDACTED}.")

    def test_url_credentials_keep_user_and_scheme(self) -> None:
        self.assertEqual(
            redact_text("connect https://alice:s3cretpw@db.example.com/x"),
            f"connect https://alice:{REDACTED}@db.example.com/x",
        )

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail jane.doe+x@example.co.uk now"), f"mail {REDACTED} now")

    def test_plain_text_is_unchanged(self) -> None:
        text = "request finished in 12ms with status 200"
        self.assertEqual(redact_text(text), text)

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text("Bearer abcdefgh12345678 and a@b.io")
        self.assertEqual(redact_text(once), once)


class TestRedactTextEdgeCases(unittest.TestCase):
    def test_empty_string_returns_empty_string(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_short_bearer_value_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("Bearer abc"), "Bearer abc")

    def test_word_containing_bearer_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("Bearers abcdefgh12345678"), "Bearers abcdefgh12345678")

    def test_already_redacted_value_is_left_alone(self) -> None:
        text = f"password={REDACTED}"
        self.assertEqual(redact_text(text), text)

    def test_multiple_emails_all_redacted(self) -> None:
        self.assertEqual(redact_text("a@x.io, b@y.org"), f"{REDACTED}, {REDACTED}")

    def test_unicode_text_is_preserved(self) -> None:
        self.assertEqual(redact_text("héllo wörld ✓"), "héllo wörld ✓")

    def test_non_str_rejected(self) -> None:
        for bad in (None, b"bytes", 3, ["x"]):
            with self.subTest(bad=bad), self.assertRaises(LogRedactionError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_returns_redaction_result_with_count(self) -> None:
        result = redact_record({"msg": "user a@b.io", "status": 200})
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result.record, {"msg": f"user {REDACTED}", "status": 200})
        self.assertEqual(result.redaction_count, 1)

    def test_secret_named_key_value_is_replaced(self) -> None:
        result = redact_record({"api_key": "plainvalue", "password": 12345, "authorization": "Basic zz"})
        self.assertEqual(result.record, {"api_key": REDACTED, "password": REDACTED, "authorization": REDACTED})
        self.assertEqual(result.redaction_count, 3)

    def test_none_under_secret_key_stays_none(self) -> None:
        self.assertEqual(redact_record({"token": None}).record, {"token": None})

    def test_secret_key_with_container_value_recurses(self) -> None:
        result = redact_record({"credentials": {"user": "bob", "secret": "xyz"}})
        self.assertEqual(result.record, {"credentials": {"user": "bob", "secret": REDACTED}})

    def test_nested_dicts_and_lists_are_walked(self) -> None:
        record = {"a": {"b": [{"c": "Bearer abcdefgh12345678"}, "ok", 1.5, True, None]}}
        result = redact_record(record)
        self.assertEqual(result.record, {"a": {"b": [{"c": f"Bearer {REDACTED}"}, "ok", 1.5, True, None]}})
        self.assertEqual(result.redaction_count, 1)

    def test_key_with_email_is_redacted(self) -> None:
        self.assertEqual(redact_record({"x@y.io": 1}).record, {REDACTED: 1})

    def test_input_is_not_mutated(self) -> None:
        record = {"msg": "a@b.io", "nested": {"token": "abc"}}
        redact_record(record)
        self.assertEqual(record, {"msg": "a@b.io", "nested": {"token": "abc"}})

    def test_empty_record_is_empty(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(record={}, redaction_count=0))

    def test_no_secrets_gives_zero_count(self) -> None:
        self.assertEqual(redact_record({"level": "info"}).redaction_count, 0)

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(AttributeError):
            result.redaction_count = 5  # type: ignore[misc]

    def test_big_int_and_float_values_are_kept(self) -> None:
        big = 10**400
        self.assertEqual(redact_record({"n": big, "f": 1e300}).record, {"n": big, "f": 1e300})

    def test_non_mapping_record_rejected(self) -> None:
        for bad in (None, [("a", 1)], "text", 3):
            with self.subTest(bad=bad), self.assertRaises(LogRedactionError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(LogRedactionError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_type_rejected(self) -> None:
        for bad in (b"bytes", {1, 2}, object()):
            with self.subTest(bad=bad), self.assertRaises(LogRedactionError):
                redact_record({"v": bad})

    def test_list_containing_list_is_handled(self) -> None:
        self.assertEqual(redact_record({"v": [[1, [2]]]}).record, {"v": [[1, [2]]]})

    def test_non_finite_float_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(LogRedactionError):
                redact_record({"v": bad})

    def test_cycle_rejected(self) -> None:
        cyclic: dict = {}
        cyclic["self"] = cyclic
        with self.assertRaises(LogRedactionError):
            redact_record(cyclic)

    def test_depth_limit_enforced(self) -> None:
        deep: list = []
        node = deep
        for _ in range(MAX_DEPTH + 5):
            child: list = []
            node.append(child)
            node = child
        with self.assertRaises(LogRedactionError):
            redact_record({"v": deep})

    def test_depth_at_limit_is_accepted(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH - 1):
            value = [value]
        self.assertEqual(redact_record({"v": value}).record, {"v": value})


class TestRedactJsonLine(unittest.TestCase):
    def test_redacts_and_sorts_keys_compactly(self) -> None:
        line = '{"msg": "mail a@b.io", "auth": "Bearer abcdefgh12345678", "level": "info"}'
        self.assertEqual(
            redact_json_line(line),
            '{"auth":"Bearer [REDACTED]","level":"info","msg":"mail [REDACTED]"}',
        )

    def test_output_is_deterministic(self) -> None:
        line = '{"b": 1, "a": {"y": 2, "x": 3}}'
        self.assertEqual(redact_json_line(line), redact_json_line(redact_json_line(line)))
        self.assertEqual(redact_json_line(line), '{"a":{"x":3,"y":2},"b":1}')

    def test_unicode_is_not_escaped(self) -> None:
        self.assertEqual(redact_json_line('{"m": "héllo"}'), '{"m":"héllo"}')

    def test_output_round_trips_as_json(self) -> None:
        out = redact_json_line('{"password": "x", "n": 1.25}')
        self.assertEqual(json.loads(out), {"n": 1.25, "password": REDACTED})

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_malformed_json_rejected(self) -> None:
        for bad in ("", "{", "not json", '{"a": 1} trailing'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactionError):
                redact_json_line(bad)

    def test_non_object_json_rejected(self) -> None:
        for bad in ("[1, 2]", "3", '"text"', "null"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactionError):
                redact_json_line(bad)

    def test_nan_constant_rejected(self) -> None:
        with self.assertRaises(LogRedactionError):
            redact_json_line('{"v": NaN}')

    def test_non_str_line_rejected(self) -> None:
        for bad in (None, b"{}", 5, {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(LogRedactionError):
                redact_json_line(bad)  # type: ignore[arg-type]

    def test_deep_json_is_rejected_cleanly(self) -> None:
        line = "[" * 100000 + "]" * 100000
        with self.assertRaises(LogRedactionError):
            redact_json_line(line)


class TestRedactLogRecords(unittest.TestCase):
    def test_results_keep_input_order(self) -> None:
        records = [{"n": 1, "msg": "a@b.io"}, {"n": 2}, {"n": 3, "token": "t"}]
        results = redact_log_records(records)
        self.assertIsInstance(results, tuple)
        self.assertEqual([r.record["n"] for r in results], [1, 2, 3])
        self.assertEqual([r.redaction_count for r in results], [1, 0, 1])

    def test_empty_sequence_gives_empty_tuple(self) -> None:
        self.assertEqual(redact_log_records([]), ())

    def test_tuple_input_accepted(self) -> None:
        self.assertEqual(len(redact_log_records(({"a": 1},))), 1)

    def test_non_sequence_rejected(self) -> None:
        for bad in (None, {"a": 1}, "text", b"bytes", 3):
            with self.subTest(bad=bad), self.assertRaises(LogRedactionError):
                redact_log_records(bad)  # type: ignore[arg-type]

    def test_bad_element_reports_index(self) -> None:
        with self.assertRaises(LogRedactionError) as ctx:
            redact_log_records([{"ok": 1}, {"bad": object()}])
        self.assertIn("record 1", str(ctx.exception))

    def test_non_mapping_element_rejected(self) -> None:
        with self.assertRaises(LogRedactionError):
            redact_log_records([{"ok": 1}, ["not", "mapping"]])  # type: ignore[list-item]


class TestErrorType(unittest.TestCase):
    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactionError, ValueError))


if __name__ == "__main__":
    unittest.main()
