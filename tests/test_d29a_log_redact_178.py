import dataclasses
import json
import unittest

from repo_ready.d29a_log_redact_178 import (
    MAX_DEPTH,
    REDACTED,
    RULES,
    SECRET_KEYS,
    LogRedactError,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped literals are assembled at run time so no full token sits in the source.
BEARER = "eyJhbGci" + "OiJIUzI1NiJ9.abc" + "DEF123"
GH_TOKEN = "ghp" + "_" + "a1B2c3D4e5F6g7H8"
SLACK_TOKEN = "xox" + "b-" + "1234567890ab"
SK_TOKEN = "sk" + "-" + "proj0123456789abcd"
API_VALUE = "k3y" + "V4lue" + "0099"


class TestRedactText(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("request completed in 12ms"), "request completed in 12ms")

    def test_bearer_token_is_redacted_keeping_scheme(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer " + BEARER), "Authorization: Bearer " + REDACTED)

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer " + BEARER), "Bearer " + REDACTED)

    def test_bearer_without_token_is_unchanged(self) -> None:
        self.assertEqual(redact_text("bearer"), "bearer")

    def test_token_prefix_github_redacted(self) -> None:
        self.assertEqual(redact_text("token=" + GH_TOKEN + " ok"), "token=" + REDACTED + " ok")

    def test_token_prefix_slack_redacted(self) -> None:
        self.assertEqual(redact_text("posted with " + SLACK_TOKEN), "posted with " + REDACTED)

    def test_token_prefix_sk_redacted(self) -> None:
        self.assertEqual(redact_text(SK_TOKEN), REDACTED)

    def test_short_prefixed_word_is_not_a_token(self) -> None:
        self.assertEqual(redact_text("sk" + "-short task-manager"), "sk" + "-short task-manager")

    def test_api_key_assignment_redacted_keeping_name(self) -> None:
        self.assertEqual(redact_text("api_key=" + API_VALUE + " next"), "api_key=" + REDACTED + " next")

    def test_api_key_quoted_value_redacted(self) -> None:
        self.assertEqual(redact_text('apiKey: "' + API_VALUE + '"'), "apiKey: " + REDACTED)

    def test_x_api_key_header_redacted(self) -> None:
        self.assertEqual(redact_text("X-API-Key: " + API_VALUE), "X-API-Key: " + REDACTED)

    def test_access_token_assignment_redacted(self) -> None:
        self.assertEqual(redact_text("access_token=abc123"), "access_token=" + REDACTED)

    def test_credential_assignment_redacted(self) -> None:
        self.assertEqual(redact_text("password=hunter2&user=bob"), "password=" + REDACTED + "&user=bob")

    def test_credential_single_quoted_redacted(self) -> None:
        self.assertEqual(redact_text("secret: 'p w'"), "secret: " + REDACTED)

    def test_email_redacted(self) -> None:
        self.assertEqual(redact_text("user jane.doe@example.org logged in"), "user [REDACTED_EMAIL] logged in")

    def test_multiple_emails_all_redacted(self) -> None:
        self.assertEqual(redact_text("a@x.io,b@y.com"), "[REDACTED_EMAIL],[REDACTED_EMAIL]")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text("Bearer " + BEARER + " a@b.co password=pw")
        self.assertEqual(redact_text(once), once)

    def test_rules_have_unique_names_in_order(self) -> None:
        names = [rule.name for rule in RULES]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names[0], "bearer_token")

    def test_redact_text_rejects_bytes(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text(b"Bearer x")  # type: ignore[arg-type]

    def test_redact_text_rejects_none(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text(None)  # type: ignore[arg-type]

    def test_redact_text_rejects_list(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text(["x"])  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, rules_applied=()))

    def test_non_secret_values_unchanged(self) -> None:
        result = redact_record({"level": "info", "count": 3, "ok": True, "ratio": 0.5, "none": None})
        self.assertEqual(result.record, {"count": 3, "level": "info", "none": None, "ok": True, "ratio": 0.5})
        self.assertEqual(result.rules_applied, ())

    def test_secret_key_value_replaced_whole(self) -> None:
        result = redact_record({"password": "hunter2", "msg": "ok"})
        self.assertEqual(result.record, {"msg": "ok", "password": REDACTED})
        self.assertEqual(result.rules_applied, ("secret_key",))

    def test_secret_key_is_case_and_dash_insensitive(self) -> None:
        result = redact_record({"X-Api-Key": 12345, "Authorization": "anything"})
        self.assertEqual(result.record, {"Authorization": REDACTED, "X-Api-Key": REDACTED})

    def test_every_secret_key_is_redacted(self) -> None:
        for key in sorted(SECRET_KEYS):
            with self.subTest(key=key):
                self.assertEqual(redact_record({key: "v"}).record, {key: REDACTED})

    def test_secret_key_with_none_value_stays_none(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertEqual(result.rules_applied, ())

    def test_secret_key_with_container_value_is_replaced(self) -> None:
        self.assertEqual(redact_record({"secret": {"a": 1}}).record, {"secret": REDACTED})

    def test_nested_strings_redacted(self) -> None:
        result = redact_record({"http": {"headers": ["Bearer " + BEARER, "ok"]}, "who": "a@b.co"})
        self.assertEqual(
            result.record,
            {"http": {"headers": ["Bearer " + REDACTED, "ok"]}, "who": "[REDACTED_EMAIL]"},
        )
        self.assertEqual(result.rules_applied, ("bearer_token", "email_address"))

    def test_tuples_are_handled_as_lists(self) -> None:
        self.assertEqual(redact_record({"v": ("a@b.co", 1)}).record, {"v": ["[REDACTED_EMAIL]", 1]})

    def test_keys_sorted_for_determinism(self) -> None:
        a = redact_record({"b": 1, "a": {"d": 2, "c": 3}})
        b = redact_record({"a": {"c": 3, "d": 2}, "b": 1})
        self.assertEqual(list(a.record), ["a", "b"])
        self.assertEqual(list(a.record["a"]), ["c", "d"])
        self.assertEqual(a, b)

    def test_input_is_not_mutated(self) -> None:
        original = {"password": "pw", "nested": {"msg": "a@b.co"}}
        snapshot = json.dumps(original, sort_keys=True)
        redact_record(original)
        self.assertEqual(json.dumps(original, sort_keys=True), snapshot)

    def test_rules_applied_sorted_and_unique(self) -> None:
        result = redact_record({"x": "a@b.co", "y": "b@c.io", "password": "p"})
        self.assertEqual(result.rules_applied, ("email_address", "secret_key"))

    def test_result_is_frozen_dataclass(self) -> None:
        result = redact_record({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.rules_applied = ()  # type: ignore[misc]

    def test_boundary_depth_allowed(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH - 1):
            value = [value]
        self.assertIsNotNone(redact_record({"v": value}))

    def test_depth_over_limit_rejected(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(LogRedactError):
            redact_record({"v": value})

    def test_cycle_rejected(self) -> None:
        cycle: list[object] = []
        cycle.append(cycle)
        with self.assertRaises(LogRedactError):
            redact_record({"v": cycle})

    def test_self_referencing_record_rejected(self) -> None:
        record: dict[str, object] = {}
        record["me"] = record
        with self.assertRaises(LogRedactError):
            redact_record(record)  # type: ignore[arg-type]

    def test_shared_non_cyclic_references_allowed(self) -> None:
        shared = ["x"]
        result = redact_record({"a": shared, "b": shared})
        self.assertEqual(result.record, {"a": ["x"], "b": ["x"]})

    def test_non_mapping_record_rejected(self) -> None:
        for bad in ([], "x", None, 3, b"{}"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_non_str_key_nested_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"outer": {(1, 2): "x"}})  # type: ignore[dict-item]

    def test_non_finite_float_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record({"v": bad})

    def test_huge_int_passes_through(self) -> None:
        big = 10**400
        self.assertEqual(redact_record({"v": big}).record, {"v": big})

    def test_unsupported_value_type_rejected(self) -> None:
        for bad in (object(), {1, 2}, b"raw", 1j):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(LogRedactError):
                    redact_record({"v": bad})  # type: ignore[dict-item]

    def test_unsupported_value_inside_list_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"v": [{"ok"}]})

    def test_list_with_nested_list_does_not_break(self) -> None:
        self.assertEqual(redact_record({"v": [[1], [2]]}).record, {"v": [[1], [2]]})


class TestRedactJsonLine(unittest.TestCase):
    def test_roundtrip_sorted_compact(self) -> None:
        line = '{"msg": "ok", "level": "info"}'
        self.assertEqual(redact_json_line(line), '{"level":"info","msg":"ok"}')

    def test_redacts_secrets_in_line(self) -> None:
        line = json.dumps({"auth": "Bearer " + BEARER, "password": "pw", "who": "a@b.co"})
        out = redact_json_line(line)
        self.assertNotIn(BEARER, out)
        self.assertNotIn("a@b.co", out)
        self.assertEqual(json.loads(out), {"auth": "Bearer " + REDACTED, "password": REDACTED, "who": "[REDACTED_EMAIL]"})

    def test_output_is_deterministic(self) -> None:
        a = redact_json_line('{"b":1,"a":2}')
        b = redact_json_line('{"a":2,"b":1}')
        self.assertEqual(a, b)

    def test_unicode_kept_unescaped(self) -> None:
        self.assertEqual(redact_json_line('{"msg":"héllo"}'), '{"msg":"héllo"}')

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_empty_line_rejected(self) -> None:
        for bad in ("", "   \n"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_malformed_json_rejected(self) -> None:
        for bad in ('{"a":', "not json", '{"a":1} trailing'):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_non_object_json_rejected(self) -> None:
        for bad in ("[1,2]", '"str"', "42", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_nan_constant_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": NaN}')

    def test_infinity_constant_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": -Infinity}')

    def test_line_must_be_str(self) -> None:
        for bad in (None, b"{}", ["{}"], 5):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)  # type: ignore[arg-type]

    def test_deep_nesting_rejected_cleanly(self) -> None:
        line = "[" * 5000 + "]" * 5000
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v":' + line + "}")

    def test_huge_integer_literal_rejected_cleanly(self) -> None:
        line = '{"v":' + "1" * 5000 + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)


class TestPublicSurface(unittest.TestCase):
    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))

    def test_redacted_marker(self) -> None:
        self.assertEqual(REDACTED, "[REDACTED]")


if __name__ == "__main__":
    unittest.main()
