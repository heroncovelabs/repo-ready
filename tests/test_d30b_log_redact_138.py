import copy
import json
import unittest

from repo_ready.d30b_log_redact_138 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Token-shaped values are assembled at run time so no credential-looking literal is stored in the source.
AWS_KEY = "AKIA" + "A" * 16
GH_TOKEN = "ghp_" + "b" * 24
SLACK_TOKEN = "xoxb-" + "1" * 12
SK_KEY = "sk-" + "c" * 20


class TestRedactTextHappy(unittest.TestCase):
    def test_bearer_token_is_redacted_and_scheme_kept(self) -> None:
        self.assertEqual(redact_text("Bearer abc.def-ghi=="), f"Bearer {REDACTED}")

    def test_bearer_match_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer xyz123"), f"bearer {REDACTED}")

    def test_aws_access_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"key={AWS_KEY}"), f"key={REDACTED}")

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"token {GH_TOKEN} end"), f"token {REDACTED} end")

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_sk_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"use {SK_KEY}"), f"use {REDACTED}")

    def test_key_value_assignment_is_redacted(self) -> None:
        self.assertEqual(redact_text("password=hunter2 user=bob"), f"password={REDACTED} user=bob")

    def test_key_colon_value_keeps_quote(self) -> None:
        self.assertEqual(redact_text('api_key: "s3cr3t"'), f'api_key: "{REDACTED}"')

    def test_url_credentials_keep_user_and_host(self) -> None:
        self.assertEqual(
            redact_text("https://alice:pw123@example.com/x"),
            f"https://alice:{REDACTED}@example.com/x",
        )

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail bob.smith+tag@example.co.uk now"), f"mail {REDACTED} now")

    def test_plain_text_is_unchanged(self) -> None:
        text = "request completed in 12ms with status ok"
        self.assertEqual(redact_text(text), text)

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"Bearer abc password=x {GH_TOKEN} a@b.io")
        self.assertEqual(redact_text(once), once)


class TestRedactTextEdges(unittest.TestCase):
    def test_empty_string_returns_empty_string(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_bearer_without_token_is_unchanged(self) -> None:
        self.assertEqual(redact_text("bearer"), "bearer")

    def test_short_sk_prefix_is_not_a_key(self) -> None:
        self.assertEqual(redact_text("sk-short"), "sk-short")

    def test_word_containing_token_is_not_treated_as_assignment(self) -> None:
        self.assertEqual(redact_text("tokenizer=fast"), "tokenizer=fast")

    def test_result_is_deterministic(self) -> None:
        text = f"{AWS_KEY} bob@example.com password=x"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_text_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(b"Bearer abc")  # type: ignore[arg-type]

    def test_none_text_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(None)  # type: ignore[arg-type]

    def test_list_text_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(["Bearer abc"])  # type: ignore[arg-type]


class TestRedactRecordHappy(unittest.TestCase):
    def test_sensitive_key_value_is_replaced(self) -> None:
        result = redact_record({"api_key": "abc", "level": "info"})
        self.assertEqual(result.record, {"api_key": REDACTED, "level": "info"})

    def test_sensitive_key_match_ignores_case_and_separators(self) -> None:
        result = redact_record({"Client-Secret": "s", "ACCESS_TOKEN": "t", "Password": "p"})
        self.assertEqual(result.record, {"Client-Secret": REDACTED, "ACCESS_TOKEN": REDACTED, "Password": REDACTED})

    def test_authorization_key_is_redacted(self) -> None:
        result = redact_record({"authorization": "Basic Zm9vOmJhcg=="})
        self.assertEqual(result.record, {"authorization": REDACTED})

    def test_non_secret_numeric_value_is_kept(self) -> None:
        result = redact_record({"status": 200, "latency": 1.5, "ok": True, "none": None})
        self.assertEqual(result.record, {"status": 200, "latency": 1.5, "ok": True, "none": None})
        self.assertEqual(result.redacted_paths, ())

    def test_sensitive_non_string_scalar_is_redacted(self) -> None:
        result = redact_record({"token": 123456789, "flag": False})
        self.assertEqual(result.record, {"token": REDACTED, "flag": False})

    def test_sensitive_key_with_null_value_stays_null(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertEqual(result.redacted_paths, ())

    def test_sensitive_container_redacts_every_leaf(self) -> None:
        result = redact_record({"credentials": {"user": "bob", "value": 42, "empty": None}})
        self.assertEqual(
            result.record,
            {"credentials": {"user": REDACTED, "value": REDACTED, "empty": None}},
        )

    def test_nested_message_string_is_scrubbed(self) -> None:
        result = redact_record({"msg": "login bob@example.com ok", "meta": {"auth": f"Bearer {GH_TOKEN}"}})
        self.assertEqual(result.record["msg"], f"login {REDACTED} ok")
        self.assertEqual(result.record["meta"]["auth"], f"Bearer {REDACTED}")

    def test_list_items_are_scrubbed_in_order(self) -> None:
        result = redact_record({"items": ["a@b.io", "plain", SLACK_TOKEN]})
        self.assertEqual(result.record, {"items": [REDACTED, "plain", REDACTED]})

    def test_tuple_becomes_list(self) -> None:
        result = redact_record({"items": ("x", "y")})
        self.assertEqual(result.record, {"items": ["x", "y"]})

    def test_redacted_paths_are_sorted_and_dotted(self) -> None:
        result = redact_record({"z": "a@b.io", "a": {"token": "t"}, "m": ["Bearer q"]})
        self.assertEqual(result.redacted_paths, ("a.token", "m[0]", "z"))

    def test_input_record_is_not_mutated(self) -> None:
        record = {"token": "t", "nested": {"msg": "bob@example.com"}}
        snapshot = copy.deepcopy(record)
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_empty_record_returns_empty_result(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, redacted_paths=()))

    def test_result_is_frozen_dataclass(self) -> None:
        result = redact_record({"a": 1})
        with self.assertRaises(AttributeError):
            result.record = {}  # type: ignore[misc]


class TestRedactRecordEdges(unittest.TestCase):
    def test_already_redacted_value_is_not_reported(self) -> None:
        result = redact_record({"token": REDACTED, "msg": REDACTED})
        self.assertEqual(result.redacted_paths, ())

    def test_depth_at_limit_is_accepted(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH - 1):
            value = {"n": value}
        result = redact_record({"root": value})
        self.assertIn("root", result.record)

    def test_depth_beyond_limit_is_rejected(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH + 5):
            value = {"n": value}
        with self.assertRaises(LogRedactError):
            redact_record({"root": value})

    def test_cyclic_mapping_is_rejected(self) -> None:
        cycle: dict[str, object] = {}
        cycle["self"] = cycle
        with self.assertRaises(LogRedactError):
            redact_record(cycle)

    def test_cyclic_list_is_rejected(self) -> None:
        cycle: list[object] = []
        cycle.append(cycle)
        with self.assertRaises(LogRedactError):
            redact_record({"items": cycle})

    def test_shared_but_acyclic_value_is_accepted(self) -> None:
        shared = {"msg": "ok"}
        result = redact_record({"a": shared, "b": shared})
        self.assertEqual(result.record, {"a": {"msg": "ok"}, "b": {"msg": "ok"}})

    def test_large_int_is_kept(self) -> None:
        big = 10**30
        self.assertEqual(redact_record({"n": big}).record, {"n": big})

    def test_int_under_huge_magnitude_does_not_overflow(self) -> None:
        huge = 10**400
        self.assertEqual(redact_record({"n": huge}).record, {"n": huge})

    def test_non_finite_float_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"x": float("nan")})

    def test_infinite_float_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"x": float("inf")})

    def test_non_string_key_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_type_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"x": object()})

    def test_set_value_is_rejected_without_hashing_it(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"x": {1, 2}})

    def test_list_holding_list_is_handled(self) -> None:
        result = redact_record({"x": [["a@b.io"], []]})
        self.assertEqual(result.record, {"x": [[REDACTED], []]})

    def test_error_names_the_offending_path(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"outer": {"bad": object()}})
        self.assertIn("outer.bad", str(ctx.exception))

    def test_non_mapping_record_is_type_error(self) -> None:
        for bad in (["token"], "token=x", 3, None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_list_record_is_not_accepted_as_empty(self) -> None:
        with self.assertRaises(TypeError):
            redact_record([])  # type: ignore[arg-type]


class TestRedactJsonLine(unittest.TestCase):
    def test_canonical_output_has_sorted_keys_and_compact_separators(self) -> None:
        line = '{"b": {"token": "t"}, "a": "bob@example.com"}'
        self.assertEqual(redact_json_line(line), f'{{"a":"{REDACTED}","b":{{"token":"{REDACTED}"}}}}')

    def test_output_is_valid_json_with_same_structure(self) -> None:
        out = redact_json_line('{"level": "info", "items": [1, 2]}')
        self.assertEqual(json.loads(out), {"level": "info", "items": [1, 2]})

    def test_equal_records_serialise_identically(self) -> None:
        first = redact_json_line('{"a": 1, "b": 2}')
        second = redact_json_line('{"b": 2, "a": 1}')
        self.assertEqual(first, second)

    def test_unicode_is_escaped_deterministically(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "caf\u00e9"}'), '{"msg":"caf\\u00e9"}')

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_empty_line_is_malformed(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line("")

    def test_truncated_json_is_malformed(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"token": "abc"')

    def test_json_array_is_not_a_log_record(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('[{"token": "abc"}]')

    def test_json_scalar_is_not_a_log_record(self) -> None:
        for line in ("42", '"text"', "null", "true"):
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_nan_constant_is_malformed(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"x": NaN}')

    def test_infinity_constant_is_malformed(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"x": -Infinity}')

    def test_duplicate_key_is_malformed(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": 1, "a": 2}')

    def test_huge_integer_literal_is_malformed_not_crash(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"n": ' + "1" * 5000 + "}")

    def test_deep_nesting_is_malformed_not_crash(self) -> None:
        line = '{"x": ' + "[" * 100000 + "]" * 100000 + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_nesting_past_limit_is_rejected(self) -> None:
        line = '{"x": ' + "[" * (MAX_DEPTH + 5) + "1" + "]" * (MAX_DEPTH + 5) + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_line_must_be_str(self) -> None:
        for bad in (b'{"a": 1}', None, {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
