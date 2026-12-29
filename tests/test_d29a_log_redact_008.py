import json
import math
import unittest

from repo_ready.d29a_log_redact_008 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped literals are assembled at run time so no source line looks like a real secret.
SK_TOKEN = "sk" + "-" + "a1b2c3d4e5f6g7h8i9j0"
AWS_KEY = "AKIA" + "0123456789ABCDEF"
GH_TOKEN = "gh" + "p_" + "A" * 36
SLACK_TOKEN = "xox" + "b-" + "1" * 12
BEARER = "Bearer " + "abcDEF123._~+/-=="


class TestRedactText(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("request finished in 12ms"), "request finished in 12ms")

    def test_bearer_token_keeps_scheme(self) -> None:
        self.assertEqual(redact_text("auth " + BEARER + " ok"), "auth Bearer " + REDACTED + " ok")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abcdefgh12"), "bearer " + REDACTED)

    def test_bearer_token_shorter_than_eight_chars_is_kept(self) -> None:
        self.assertEqual(redact_text("Bearer abc"), "Bearer abc")

    def test_word_containing_bearer_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("unbearable abcdefgh12"), "unbearable abcdefgh12")

    def test_key_value_pair_is_redacted(self) -> None:
        self.assertEqual(redact_text("api_key=abc123"), "api_key=" + REDACTED)

    def test_key_value_with_colon_and_spaces(self) -> None:
        self.assertEqual(redact_text("password : hunter2"), "password : " + REDACTED)

    def test_quoted_value_keeps_quotes(self) -> None:
        self.assertEqual(redact_text('"secret": "s3cr3t"'), '"secret": "' + REDACTED + '"')

    def test_single_quoted_value_keeps_quotes(self) -> None:
        self.assertEqual(redact_text("token='abc'"), "token='" + REDACTED + "'")

    def test_compound_key_names_match(self) -> None:
        self.assertEqual(redact_text("x-access-token=zz9"), "x-access-token=" + REDACTED)
        self.assertEqual(redact_text("client_secret=zz9"), "client_secret=" + REDACTED)
        self.assertEqual(redact_text("private_key=zz9"), "private_key=" + REDACTED)

    def test_key_value_stops_at_separator(self) -> None:
        self.assertEqual(redact_text("token=abc, user=bob"), "token=" + REDACTED + ", user=bob")

    def test_key_value_with_empty_value_is_kept(self) -> None:
        self.assertEqual(redact_text("token="), "token=")

    def test_name_ending_in_token_plural_is_not_a_credential(self) -> None:
        self.assertEqual(redact_text("max_tokens=512"), "max_tokens=512")

    def test_already_redacted_value_is_not_counted_twice(self) -> None:
        once = redact_text("token=abc123")
        self.assertEqual(redact_text(once), once)

    def test_openai_style_key_literal(self) -> None:
        self.assertEqual(redact_text("key " + SK_TOKEN + " end"), "key " + REDACTED + " end")

    def test_aws_access_key_literal(self) -> None:
        self.assertEqual(redact_text(AWS_KEY), REDACTED)

    def test_github_token_literal(self) -> None:
        self.assertEqual(redact_text(GH_TOKEN), REDACTED)

    def test_slack_token_literal(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_short_sk_prefix_is_not_a_token(self) -> None:
        self.assertEqual(redact_text("s" + "k-short"), "s" + "k-short")

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("user jane.doe+ops@mail.example.org logged in"), "user " + REDACTED + " logged in")

    def test_text_without_tld_is_not_an_email(self) -> None:
        self.assertEqual(redact_text("user@localhost"), "user@localhost")

    def test_redaction_is_idempotent(self) -> None:
        text = "Bearer abcdefgh12 bob@example.com api_key=zz sk-" + "q" * 20
        once = redact_text(text)
        self.assertEqual(redact_text(once), once)

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"token=abc", 5, ["token=abc"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result.record, {})
        self.assertEqual(result.redactions, ())
        self.assertEqual(result.total, 0)

    def test_plain_values_pass_through(self) -> None:
        record = {"n": 1, "f": 1.5, "b": True, "z": None, "s": "ok"}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.total, 0)

    def test_sensitive_key_value_is_replaced_whatever_its_type(self) -> None:
        result = redact_record({"password": 1234, "api_key": ["a", "b"], "authToken": {"x": 1}})
        self.assertEqual(result.record, {"password": REDACTED, "api_key": REDACTED, "authToken": REDACTED})
        self.assertEqual(result.redactions, (("sensitive_key", 3),))

    def test_sensitive_key_with_none_value_is_kept(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertEqual(result.total, 0)

    def test_string_values_are_text_redacted(self) -> None:
        result = redact_record({"msg": "bob@example.com sent " + BEARER})
        self.assertEqual(result.record, {"msg": REDACTED + " sent Bearer " + REDACTED})
        self.assertEqual(result.redactions, (("bearer_token", 1), ("email", 1)))

    def test_nested_mappings_and_lists_are_walked(self) -> None:
        record = {"outer": {"items": ["ok", {"dsn": "password=pw1"}, ("bob@example.com",)]}}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"outer": {"items": ["ok", {"dsn": "password=" + REDACTED}, [REDACTED]]}},
        )

    def test_tuples_become_lists(self) -> None:
        self.assertEqual(redact_record({"t": (1, 2)}).record, {"t": [1, 2]})

    def test_redactions_are_sorted_by_category(self) -> None:
        result = redact_record({"a": "bob@example.com", "token": "x", "b": "api_key=zz"})
        self.assertEqual(
            result.redactions,
            (("credential_value", 1), ("email", 1), ("sensitive_key", 1)),
        )
        self.assertEqual(result.total, 3)

    def test_input_is_not_mutated(self) -> None:
        record = {"token": "abc", "nested": {"msg": "bob@example.com"}}
        before = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), before)

    def test_deterministic_output(self) -> None:
        record = {"b": "x@example.com", "a": {"token": "t"}}
        self.assertEqual(redact_record(record), redact_record(record))

    def test_depth_limit_accepts_boundary(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["k"] = {}
            node = node["k"]
        self.assertEqual(redact_record(record).total, 0)

    def test_depth_limit_rejects_beyond_boundary(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 1):
            node["k"] = {}
            node = node["k"]
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_cycle_is_rejected(self) -> None:
        record: dict = {}
        record["self"] = record
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_shared_non_cyclic_reference_is_allowed(self) -> None:
        shared = ["x"]
        result = redact_record({"a": shared, "b": shared})
        self.assertEqual(result.record, {"a": ["x"], "b": ["x"]})

    def test_non_finite_floats_are_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"v": bad})

    def test_large_int_is_accepted(self) -> None:
        big = 10**400
        self.assertEqual(redact_record({"v": big}).record, {"v": big})

    def test_unsupported_value_type_is_rejected(self) -> None:
        for bad in (object(), {1, 2}, b"bytes"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": bad})

    def test_non_string_key_is_rejected(self) -> None:
        for bad in (1, None, ("a",)):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({bad: "v"})

    def test_rejects_non_mapping_record(self) -> None:
        for bad in (None, [], "token=x", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]


class TestRedactJsonLine(unittest.TestCase):
    def test_output_has_sorted_compact_keys(self) -> None:
        line = redact_json_line('{"b": 1, "a": "ok"}')
        self.assertEqual(line, '{"a":"ok","b":1}')

    def test_redacts_and_round_trips(self) -> None:
        line = redact_json_line(
            '{"msg": "login bob@example.com", "api_key": "k1", "n": 2, "meta": {"auth": "Bearer abcdefgh12"}}'
        )
        self.assertEqual(
            json.loads(line),
            {
                "api_key": REDACTED,
                "meta": {"auth": "Bearer " + REDACTED},
                "msg": "login " + REDACTED,
                "n": 2,
            },
        )

    def test_is_deterministic(self) -> None:
        raw = '{"z": "x@example.com", "a": {"password": "p"}}'
        self.assertEqual(redact_json_line(raw), redact_json_line(raw))

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_malformed_json_is_rejected(self) -> None:
        for bad in ("", "{", "not json", '{"a": 1} trailing'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_object_json_is_rejected(self) -> None:
        for bad in ("[]", '"text"', "12", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_nan_constant_is_rejected(self) -> None:
        for bad in ('{"v": NaN}', '{"v": Infinity}', '{"v": -Infinity}'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"{}", {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]


class TestRedactionResult(unittest.TestCase):
    def test_result_is_frozen(self) -> None:
        result = redact_record({"a": 1})
        with self.assertRaises(AttributeError):
            result.record = {}  # type: ignore[misc]

    def test_total_sums_categories(self) -> None:
        result = RedactionResult(record={}, redactions=(("email", 2), ("sensitive_key", 3)))
        self.assertEqual(result.total, 5)


if __name__ == "__main__":
    unittest.main()
