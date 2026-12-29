import json
import math
import unittest

from repo_ready.d29a_log_redact_028 import (
    MAX_DEPTH,
    REDACTED,
    REDACTED_EMAIL,
    RedactionFinding,
    RedactionResult,
    redact_json_log_line,
    redact_record,
    redact_text,
)

# Secret-shaped fixtures are assembled at run time so no literal token appears in source.
AWS_KEY = "AK" + "IA" + "A" * 16
GITHUB_TOKEN = "gh" + "p_" + "a" * 36
SLACK_TOKEN = "xo" + "xb-" + "1" * 12
SK_KEY = "s" + "k-" + "b" * 24


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_replaced(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.def-123=="), "Authorization: Bearer [REDACTED]")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer xyz123"), "Bearer [REDACTED]")

    def test_bearer_without_token_is_untouched(self) -> None:
        self.assertEqual(redact_text("bearer"), "bearer")

    def test_basic_auth_is_replaced(self) -> None:
        self.assertEqual(redact_text("Basic dXNlcjpwYXNz"), "Basic [REDACTED]")

    def test_short_basic_word_is_untouched(self) -> None:
        self.assertEqual(redact_text("Basic plan"), "Basic plan")

    def test_key_value_api_key_is_replaced(self) -> None:
        self.assertEqual(redact_text("api_key=abc123 rest"), "api_key=[REDACTED] rest")

    def test_key_value_with_colon_and_spaces(self) -> None:
        self.assertEqual(redact_text("password: hunter2"), "password: [REDACTED]")

    def test_quoted_json_style_value_keeps_quotes(self) -> None:
        self.assertEqual(redact_text('{"client_secret": "s3cr3t"}'), '{"client_secret": "[REDACTED]"}')

    def test_access_token_assignment(self) -> None:
        self.assertEqual(redact_text("access-token=tok&x=1"), "access-token=[REDACTED]&x=1")

    def test_aws_access_key_id_is_replaced(self) -> None:
        self.assertEqual(redact_text(f"key {AWS_KEY} end"), f"key {REDACTED} end")

    def test_github_token_is_replaced(self) -> None:
        self.assertEqual(redact_text(f"token {GITHUB_TOKEN}"), f"token {REDACTED}")

    def test_slack_token_is_replaced(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_sk_key_is_replaced(self) -> None:
        self.assertEqual(redact_text(SK_KEY), REDACTED)

    def test_short_sk_word_is_untouched(self) -> None:
        self.assertEqual(redact_text("s" + "k-short"), "s" + "k-short")

    def test_url_credentials_keep_scheme_and_host(self) -> None:
        self.assertEqual(
            redact_text("connect https://admin:pw@db.example.org/x"),
            f"connect https://{REDACTED}@db.example.org/x",
        )

    def test_email_is_replaced(self) -> None:
        self.assertEqual(redact_text("user jane.doe+x@mail.example.com logged in"), f"user {REDACTED_EMAIL} logged in")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("request finished in 12ms"), "request finished in 12ms")

    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"Bearer abc and {GITHUB_TOKEN} and a@b.io")
        self.assertEqual(redact_text(once), once)

    def test_rejects_bytes(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(b"Bearer abc")  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(None)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_returns_redaction_result(self) -> None:
        result = redact_record({"msg": "ok"})
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result.record, {"msg": "ok"})
        self.assertEqual(result.findings, ())

    def test_empty_record_is_allowed(self) -> None:
        result = redact_record({})
        self.assertEqual(result.record, {})
        self.assertEqual(result.findings, ())

    def test_string_values_are_redacted(self) -> None:
        result = redact_record({"msg": "Bearer tok123", "who": "a@b.co"})
        self.assertEqual(result.record, {"msg": "Bearer [REDACTED]", "who": REDACTED_EMAIL})

    def test_secret_named_key_replaces_whole_value(self) -> None:
        result = redact_record({"api_key": "anything", "Password": "p", "authorization": "Basic dXNlcjpwYXNz"})
        self.assertEqual(result.record, {"api_key": REDACTED, "Password": REDACTED, "authorization": REDACTED})

    def test_secret_named_key_with_non_string_scalar_is_redacted(self) -> None:
        result = redact_record({"client_secret": 12345, "token_secret": True})
        self.assertEqual(result.record, {"client_secret": REDACTED, "token_secret": REDACTED})

    def test_secret_key_with_none_stays_none(self) -> None:
        result = redact_record({"password": None})
        self.assertEqual(result.record, {"password": None})
        self.assertEqual(result.findings, ())

    def test_secret_key_with_empty_string_is_redacted(self) -> None:
        result = redact_record({"password": ""})
        self.assertEqual(result.record, {"password": REDACTED})

    def test_non_secret_key_named_token_count_is_untouched(self) -> None:
        result = redact_record({"token_count": 7, "tokens": "5"})
        self.assertEqual(result.record, {"token_count": 7, "tokens": "5"})

    def test_nested_mapping_and_list_are_walked(self) -> None:
        record = {"req": {"headers": [{"auth": f"Bearer {GITHUB_TOKEN}"}, "plain"]}}
        result = redact_record(record)
        self.assertEqual(result.record, {"req": {"headers": [{"auth": f"Bearer {REDACTED}"}, "plain"]}})

    def test_tuples_are_treated_like_lists(self) -> None:
        result = redact_record({"items": ("a@b.co", 1)})
        self.assertEqual(result.record, {"items": [REDACTED_EMAIL, 1]})

    def test_scalars_pass_through(self) -> None:
        record = {"n": 0, "big": 10**30, "f": 1.5, "t": True, "f0": False, "none": None}
        self.assertEqual(redact_record(record).record, record)

    def test_empty_containers_pass_through(self) -> None:
        record = {"a": [], "b": {}, "c": ""}
        self.assertEqual(redact_record(record).record, record)

    def test_input_is_not_mutated(self) -> None:
        record = {"msg": "Bearer tok", "nested": {"password": "x"}}
        redact_record(record)
        self.assertEqual(record, {"msg": "Bearer tok", "nested": {"password": "x"}})

    def test_findings_are_sorted_and_typed(self) -> None:
        result = redact_record({"b": "a@b.co", "a": f"Bearer t {GITHUB_TOKEN}", "c": {"secret": "x"}})
        self.assertEqual(
            result.findings,
            (
                RedactionFinding("$.a", "api_key"),
                RedactionFinding("$.a", "bearer_token"),
                RedactionFinding("$.b", "email"),
                RedactionFinding("$.c.secret", "secret_field"),
            ),
        )

    def test_finding_counts_each_occurrence(self) -> None:
        result = redact_record({"msg": "a@b.co and c@d.io"})
        self.assertEqual(result.findings, (RedactionFinding("$.msg", "email"), RedactionFinding("$.msg", "email")))

    def test_findings_path_uses_list_index(self) -> None:
        result = redact_record({"xs": ["ok", "Bearer t"]})
        self.assertEqual(result.findings, (RedactionFinding("$.xs[1]", "bearer_token"),))

    def test_same_input_gives_same_output(self) -> None:
        record = {"z": "a@b.co", "y": {"api_key": "k"}, "x": ["Bearer q"]}
        self.assertEqual(redact_record(record), redact_record(record))

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            redact_record(["not", "a", "mapping"])  # type: ignore[arg-type]

    def test_rejects_none_record(self) -> None:
        with self.assertRaises(TypeError):
            redact_record(None)  # type: ignore[arg-type]

    def test_rejects_non_string_key(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_rejects_non_string_nested_key(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"outer": {("a",): "x"}})  # type: ignore[dict-item]

    def test_rejects_set_value(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"s": {1, 2}})

    def test_rejects_bytes_value(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"b": b"raw"})

    def test_rejects_object_value(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"o": object()})

    def test_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            redact_record({"f": math.nan})

    def test_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            redact_record({"f": math.inf})

    def test_rejects_non_finite_under_secret_key(self) -> None:
        with self.assertRaises(ValueError):
            redact_record({"password": math.nan})

    def test_huge_int_is_accepted_without_overflow(self) -> None:
        huge = 10**400
        self.assertEqual(redact_record({"n": huge}).record, {"n": huge})

    def test_depth_at_limit_is_accepted(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["c"] = {}
            node = node["c"]
        self.assertEqual(len(redact_record(record).findings), 0)

    def test_depth_over_limit_is_rejected(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 5):
            node["c"] = {}
            node = node["c"]
        with self.assertRaises(ValueError):
            redact_record(record)


class TestRedactJsonLogLine(unittest.TestCase):
    def test_redacts_json_object_line(self) -> None:
        line = json.dumps({"level": "info", "auth": "Bearer abc", "user": "a@b.co"})
        out = redact_json_log_line(line)
        self.assertEqual(
            json.loads(out),
            {"level": "info", "auth": "Bearer " + REDACTED, "user": REDACTED_EMAIL},
        )

    def test_output_is_compact_and_key_order_is_kept(self) -> None:
        out = redact_json_log_line('{"b": 1, "a": "x"}')
        self.assertEqual(out, '{"b":1,"a":"x"}')

    def test_output_is_deterministic(self) -> None:
        line = json.dumps({"password": "p", "z": [1, 2]})
        self.assertEqual(redact_json_log_line(line), redact_json_log_line(line))

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_log_line("{}"), "{}")

    def test_rejects_non_string_line(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_log_line({"a": 1})  # type: ignore[arg-type]

    def test_rejects_empty_line(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_log_line("")

    def test_rejects_invalid_json(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_log_line("{not json")

    def test_rejects_json_array(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_log_line('["a"]')

    def test_rejects_json_scalar(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_log_line("42")

    def test_rejects_non_finite_json_number(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_log_line('{"f": NaN}')


if __name__ == "__main__":
    unittest.main()
