import json
import unittest

from repo_ready.d29a_log_redact_158 import (
    MAX_DEPTH,
    MAX_INT_BITS,
    REDACTED,
    REDACTED_EMAIL,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped values are assembled at run time so no literal looks like a secret.
SK_KEY = "sk-" + "a1B2c3D4e5F6g7H8"
GHP_TOKEN = "ghp" + "_" + "Z9y8X7w6V5u4T3s2"
SLACK_TOKEN = "xoxb" + "-" + "1" * 12
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"


class TestRedactTextHappy(unittest.TestCase):
    def test_bearer_token_is_replaced(self) -> None:
        self.assertEqual(redact_text("Bearer abc.def-123"), f"Bearer {REDACTED}")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer xyz=="), f"Bearer {REDACTED}")

    def test_sk_key_is_replaced(self) -> None:
        self.assertEqual(redact_text(f"key {SK_KEY} end"), f"key {REDACTED} end")

    def test_github_token_is_replaced(self) -> None:
        self.assertEqual(redact_text(GHP_TOKEN), REDACTED)

    def test_slack_token_is_replaced(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_aws_access_key_is_replaced(self) -> None:
        self.assertEqual(redact_text(AWS_KEY), REDACTED)

    def test_password_assignment_keeps_key(self) -> None:
        self.assertEqual(redact_text("password=hunter2"), f"password={REDACTED}")

    def test_api_key_colon_form_keeps_key(self) -> None:
        self.assertEqual(redact_text("api_key: XYZ123"), f"api_key: {REDACTED}")

    def test_quoted_secret_value_is_replaced(self) -> None:
        self.assertEqual(redact_text('"token": "abc123"'), f'"token": "{REDACTED}"')

    def test_url_credentials_are_replaced(self) -> None:
        self.assertEqual(
            redact_text("https://user:pass@host/x"), f"https://{REDACTED}@host/x"
        )

    def test_email_is_replaced(self) -> None:
        self.assertEqual(redact_text("mail bob.s+x@example.co.uk now"), f"mail {REDACTED_EMAIL} now")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("request finished in 12ms"), "request finished in 12ms")

    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"Bearer abc {SK_KEY} bob@example.com password=x")
        self.assertEqual(redact_text(once), once)


class TestRedactTextEdges(unittest.TestCase):
    def test_word_token_in_prose_without_separator_is_kept(self) -> None:
        self.assertEqual(redact_text("token count is 4"), "token count is 4")

    def test_basic_word_is_not_treated_as_credential(self) -> None:
        self.assertEqual(redact_text("Basic plan"), "Basic plan")

    def test_short_sk_prefix_is_not_a_key(self) -> None:
        self.assertEqual(redact_text("sk-short"), "sk-short")

    def test_email_without_domain_dot_is_kept(self) -> None:
        self.assertEqual(redact_text("user@localhost"), "user@localhost")

    def test_multiple_secrets_all_replaced(self) -> None:
        text = "password=a token=b secret=c"
        self.assertEqual(
            redact_text(text),
            f"password={REDACTED} token={REDACTED} secret={REDACTED}",
        )

    def test_unicode_text_survives(self) -> None:
        self.assertEqual(redact_text("héllo wörld ✓"), "héllo wörld ✓")

    def test_text_type_errors(self) -> None:
        for bad in (None, b"Bearer x", 3, ["Bearer x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_returns_result_with_sorted_keys(self) -> None:
        result = redact_record({"b": 1, "a": "x"})
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(list(result.record), ["a", "b"])
        self.assertEqual(result.record, {"a": "x", "b": 1})

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult({}, 0))

    def test_sensitive_key_value_is_replaced_wholesale(self) -> None:
        result = redact_record({"password": "hunter2", "msg": "ok"})
        self.assertEqual(result.record, {"msg": "ok", "password": REDACTED})
        self.assertEqual(result.redaction_count, 1)

    def test_sensitive_key_names_are_normalised(self) -> None:
        for key in ("API_KEY", "api-key", "Authorization", "client_secret", "X-Api-Key"):
            with self.subTest(key=key):
                result = redact_record({key: "v"})
                self.assertEqual(result.record[key], REDACTED)

    def test_sensitive_key_with_none_stays_none(self) -> None:
        self.assertEqual(redact_record({"token": None}).record, {"token": None})

    def test_sensitive_key_with_nested_container_is_replaced(self) -> None:
        result = redact_record({"secret": {"inner": [1, "x"]}})
        self.assertEqual(result.record, {"secret": REDACTED})

    def test_nested_strings_are_redacted(self) -> None:
        result = redact_record({"outer": {"msg": f"Bearer {SK_KEY}"}, "list": ["bob@example.com", 2]})
        self.assertEqual(
            result.record,
            {"list": [REDACTED_EMAIL, 2], "outer": {"msg": f"Bearer {REDACTED}"}},
        )
        self.assertEqual(result.redaction_count, 2)

    def test_tuple_is_accepted_and_returned_as_list(self) -> None:
        self.assertEqual(redact_record({"t": (1, "a")}).record, {"t": [1, "a"]})

    def test_scalars_pass_through(self) -> None:
        record = {"b": True, "n": None, "i": -7, "f": 2.5, "s": ""}
        self.assertEqual(redact_record(record).record, record)
        self.assertEqual(redact_record(record).redaction_count, 0)

    def test_input_is_not_mutated(self) -> None:
        source = {"password": "x", "nested": {"msg": "bob@example.com"}}
        before = json.dumps(source, sort_keys=True)
        redact_record(source)
        self.assertEqual(json.dumps(source, sort_keys=True), before)

    def test_boundary_integer_at_limit_is_accepted(self) -> None:
        limit = (1 << (MAX_INT_BITS - 1)) - 1
        self.assertEqual(redact_record({"n": limit}).record, {"n": limit})

    def test_integer_over_limit_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_record({"n": 1 << MAX_INT_BITS})

    def test_huge_integer_does_not_overflow_float_path(self) -> None:
        with self.assertRaises(ValueError):
            redact_record({"n": 10**400})

    def test_nan_and_infinity_are_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_record({"f": bad})

    def test_unsupported_value_type_is_rejected(self) -> None:
        for bad in (set(), {1}, b"bytes", object(), lambda: 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"x": bad})  # type: ignore[dict-item]

    def test_list_holding_list_is_accepted_not_hashed(self) -> None:
        self.assertEqual(redact_record({"x": [[1], [2]]}).record, {"x": [[1], [2]]})

    def test_non_string_key_is_rejected(self) -> None:
        for bad in (1, None, ("a",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({bad: "x"})  # type: ignore[dict-item]

    def test_non_string_key_in_nested_mapping_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"outer": {2: "x"}})

    def test_non_mapping_record_is_rejected(self) -> None:
        for bad in (None, [], "text", 3, [("a", 1)]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_sensitive_subtree_still_validated(self) -> None:
        with self.assertRaises(ValueError):
            redact_record({"token": {"x": float("nan")}})

    def test_sensitive_scalar_still_validated(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"password": object()})  # type: ignore[dict-item]

    def test_depth_limit_is_enforced(self) -> None:
        nested: object = "leaf"
        for _ in range(MAX_DEPTH + 5):
            nested = [nested]
        with self.assertRaises(ValueError):
            redact_record({"deep": nested})  # type: ignore[dict-item]

    def test_self_referencing_record_is_rejected(self) -> None:
        loop: list[object] = []
        loop.append(loop)
        with self.assertRaises(ValueError):
            redact_record({"loop": loop})  # type: ignore[dict-item]

    def test_output_is_deterministic(self) -> None:
        a = redact_record({"z": 1, "a": {"y": "x", "b": "bob@example.com"}})
        b = redact_record({"a": {"b": "bob@example.com", "y": "x"}, "z": 1})
        self.assertEqual(a, b)


class TestRedactJsonLine(unittest.TestCase):
    def test_line_is_redacted_and_sorted(self) -> None:
        line = json.dumps({"b": 1, "a": {"password": "x", "msg": f"sk {SK_KEY}"}})
        out = redact_json_line(line)
        self.assertEqual(
            out,
            '{"a":{"msg":"sk [REDACTED]","password":"[REDACTED]"},"b":1}',
        )

    def test_output_is_compact_and_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"m": "é"}'), '{"m":"é"}')

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_invalid_json_is_value_error(self) -> None:
        for bad in ("", "{", "not json", '{"a": 1} trailing'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_non_object_json_is_value_error(self) -> None:
        for bad in ("[1, 2]", '"text"', "3", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_nan_literal_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line('{"x": NaN}')

    def test_oversized_integer_literal_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line('{"x": ' + "1" * 5000 + "}")

    def test_deep_nesting_is_value_error(self) -> None:
        line = '{"x": ' + "[" * 5000 + "]" * 5000 + "}"
        with self.assertRaises(ValueError):
            redact_json_line(line)

    def test_non_string_line_is_type_error(self) -> None:
        for bad in (None, b"{}", 1, {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
