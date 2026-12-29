import json
import unittest

from repo_ready.d29a_log_redact_138 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionResult,
    redact_json_line,
    redact_jsonl,
    redact_record,
    redact_text,
)

# Token-shaped fixtures are assembled at run time so no literal credential appears in source.
SK_TOKEN = "sk" + "-" + "1" * 12
GH_TOKEN = "ghp" + "_" + "a" * 36
AWS_KEY = "AKIA" + "B" * 16
SLACK_TOKEN = "xox" + "b" + "-" + "1" * 12


class TestRedactTextHappy(unittest.TestCase):
    def test_bearer_token_is_replaced(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.def-ghi"), f"Authorization: Bearer {REDACTED}")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer xyz123"), f"Bearer {REDACTED}")

    def test_sk_token_is_replaced(self) -> None:
        self.assertEqual(redact_text(f"key={SK_TOKEN} end"), f"key={REDACTED} end")

    def test_github_token_is_replaced(self) -> None:
        self.assertEqual(redact_text(f"tok {GH_TOKEN}"), f"tok {REDACTED}")

    def test_aws_access_key_is_replaced(self) -> None:
        self.assertEqual(redact_text(f"id {AWS_KEY}"), f"id {REDACTED}")

    def test_slack_token_is_replaced(self) -> None:
        self.assertEqual(redact_text(f"slack {SLACK_TOKEN}"), f"slack {REDACTED}")

    def test_api_key_assignment_keeps_name(self) -> None:
        self.assertEqual(redact_text("api_key=abc123 next"), f"api_key={REDACTED} next")

    def test_api_key_hyphenated_name_with_colon(self) -> None:
        self.assertEqual(redact_text("api-key: zzz999"), f"api-key: {REDACTED}")

    def test_quoted_password_keeps_quotes(self) -> None:
        self.assertEqual(redact_text('password="hunter2"'), f'password="{REDACTED}"')

    def test_client_secret_assignment(self) -> None:
        self.assertEqual(redact_text("client_secret=s3cr3t&x=1"), f"client_secret={REDACTED}&x=1")

    def test_url_credentials_are_replaced(self) -> None:
        self.assertEqual(
            redact_text("connect https://bob:pw123@db.example.com/x"),
            f"connect https://{REDACTED}@db.example.com/x",
        )

    def test_email_is_replaced(self) -> None:
        self.assertEqual(redact_text("user jane.doe+ci@example.co.uk logged in"), f"user {REDACTED} logged in")

    def test_plain_text_unchanged(self) -> None:
        text = "GET /health 200 in 3ms"
        self.assertEqual(redact_text(text), text)

    def test_empty_string_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"Bearer abc password=pw {SK_TOKEN} a@b.io https://u:p@h")
        self.assertEqual(redact_text(once), once)

    def test_redaction_is_deterministic(self) -> None:
        text = f"Bearer abc {SK_TOKEN} a@b.io"
        self.assertEqual(redact_text(text), redact_text(text))


class TestRedactTextErrors(unittest.TestCase):
    def test_non_str_raises_type_error(self) -> None:
        for bad in (None, b"Bearer x", 5, ["Bearer x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_returns_result_with_count(self) -> None:
        result = redact_record({"msg": "hi", "auth": f"Bearer {SK_TOKEN}"})
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result.value, {"msg": "hi", "auth": f"Bearer {REDACTED}"})
        self.assertEqual(result.redactions, 1)

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(value={}, redactions=0))

    def test_clean_record_has_no_redactions(self) -> None:
        self.assertEqual(redact_record({"level": "info", "n": 3}).redactions, 0)

    def test_sensitive_key_hides_scalar_value(self) -> None:
        self.assertEqual(redact_record({"password": "pw"}).value, {"password": REDACTED})

    def test_sensitive_key_hides_non_string_value(self) -> None:
        self.assertEqual(redact_record({"api_key": 12345}).value, {"api_key": REDACTED})

    def test_sensitive_key_hides_container(self) -> None:
        self.assertEqual(redact_record({"credentials": {"user": "x"}}).value, {"credentials": REDACTED})

    def test_sensitive_key_none_is_kept(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.value, {"token": None})
        self.assertEqual(result.redactions, 0)

    def test_sensitive_key_suffix_match(self) -> None:
        self.assertEqual(redact_record({"github_token": "x"}).value, {"github_token": REDACTED})

    def test_sensitive_key_normalises_case_and_hyphen(self) -> None:
        self.assertEqual(redact_record({"Api-Key": "x"}).value, {"Api-Key": REDACTED})

    def test_non_sensitive_key_is_not_hidden(self) -> None:
        self.assertEqual(redact_record({"sort_key": "abc"}).value, {"sort_key": "abc"})

    def test_nested_strings_are_redacted(self) -> None:
        record = {"http": {"headers": ["Bearer tok1", "ok"]}, "who": "a@b.io"}
        result = redact_record(record)
        self.assertEqual(result.value, {"http": {"headers": [f"Bearer {REDACTED}", "ok"]}, "who": REDACTED})
        self.assertEqual(result.redactions, 2)

    def test_tuple_becomes_list(self) -> None:
        self.assertEqual(redact_record({"xs": (1, "a")}).value, {"xs": [1, "a"]})

    def test_key_order_is_preserved(self) -> None:
        self.assertEqual(list(redact_record({"b": 1, "a": 2}).value), ["b", "a"])

    def test_input_is_not_mutated(self) -> None:
        record = {"msg": "Bearer tok", "nested": {"password": "pw"}}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_boundary_depth_is_allowed(self) -> None:
        record: dict[str, object] = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            child: dict[str, object] = {}
            node["c"] = child
            node = child
        node["leaf"] = "ok"
        redact_record(record)  # must not raise

    def test_depth_over_limit_raises(self) -> None:
        value: object = "x"
        for _ in range(MAX_DEPTH + 2):
            value = {"c": value}
        with self.assertRaises(LogRedactError):
            redact_record(value)  # type: ignore[arg-type]

    def test_non_mapping_raises_type_error(self) -> None:
        for bad in (None, [], "text", 3, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_raises_type_error(self) -> None:
        for bad in ({1, 2}, b"bytes", object()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": bad})  # type: ignore[dict-item]

    def test_unsupported_value_under_sensitive_key_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"token": {1, 2}})  # type: ignore[dict-item]

    def test_non_finite_float_raises(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"v": bad})

    def test_finite_float_is_kept(self) -> None:
        self.assertEqual(redact_record({"v": 1.5}).value, {"v": 1.5})

    def test_huge_int_is_kept_without_overflow(self) -> None:
        big = 10**400
        self.assertEqual(redact_record({"v": big}).value, {"v": big})

    def test_bool_and_none_are_kept(self) -> None:
        self.assertEqual(redact_record({"a": True, "b": None}).value, {"a": True, "b": None})


class TestRedactJsonLine(unittest.TestCase):
    def test_sorted_compact_output(self) -> None:
        line = redact_json_line('{"b": 1, "a": {"z": "a@b.io", "y": 2}}')
        self.assertEqual(line, f'{{"a":{{"y":2,"z":"{REDACTED}"}},"b":1}}')

    def test_output_is_valid_json(self) -> None:
        out = redact_json_line('{"authorization": "Bearer x", "msg": "ok"}')
        self.assertEqual(json.loads(out), {"authorization": REDACTED, "msg": "ok"})

    def test_deterministic_output(self) -> None:
        line = '{"m": "Bearer t", "k": 1}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_malformed_json_raises(self) -> None:
        for bad in ("", "{", "not json", '{"a": 1,}'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_object_json_raises(self) -> None:
        for bad in ("[]", "1", '"s"', "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_nan_constant_raises(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": NaN}')

    def test_infinity_constant_raises(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": Infinity}')

    def test_deep_nesting_raises_log_error(self) -> None:
        line = "[" * 5000 + "]" * 5000
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_non_str_raises_type_error(self) -> None:
        for bad in (None, b"{}", 1, {}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]


class TestRedactJsonl(unittest.TestCase):
    def test_empty_text_yields_empty_list(self) -> None:
        self.assertEqual(redact_jsonl(""), [])

    def test_blank_lines_are_skipped(self) -> None:
        text = '{"a": 1}\n\n   \n{"b": "Bearer t"}\n'
        self.assertEqual(redact_jsonl(text), ['{"a":1}', f'{{"b":"Bearer {REDACTED}"}}'])

    def test_order_is_preserved(self) -> None:
        text = '{"n": 2}\n{"n": 1}'
        self.assertEqual(redact_jsonl(text), ['{"n":2}', '{"n":1}'])

    def test_malformed_line_raises(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_jsonl('{"a": 1}\nbroken\n')

    def test_non_str_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_jsonl(["{}"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
