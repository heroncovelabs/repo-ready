import json
import unittest

from repo_ready.d30a_log_redact_088 import (
    EMAIL_REDACTED,
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped values are assembled at run time so no literal token appears in source.
SK_KEY = "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0"
AWS_KEY = "AKIA" + "IOSFODNN7EXAMPLE"
GH_TOKEN = "gh" + "p_" + "A" * 20 + "bcdef"
SLACK_TOKEN = "xox" + "b-" + "1" * 12
BEARER = "Bearer " + "eyJhbGciOi.payload_part-1/2+3=="


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_redacted_and_prefix_kept(self) -> None:
        self.assertEqual(redact_text("auth: " + BEARER), "auth: Bearer " + REDACTED)

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abc.def"), "bearer " + REDACTED)

    def test_api_key_shapes_are_redacted(self) -> None:
        for value in (SK_KEY, AWS_KEY, GH_TOKEN, SLACK_TOKEN):
            with self.subTest(value=value[:6]):
                self.assertEqual(redact_text("key " + value + " end"), "key " + REDACTED + " end")

    def test_short_key_like_text_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("sk-short AKIA123 xoxb-1"), "sk-short AKIA123 xoxb-1")

    def test_url_credentials_keep_user_and_host(self) -> None:
        self.assertEqual(
            redact_text("connect https://svc:hunter2@db.example.com/x"),
            "connect https://svc:" + REDACTED + "@db.example.com/x",
        )

    def test_url_without_password_is_untouched(self) -> None:
        self.assertEqual(redact_text("see https://example.com/a?b=c"), "see https://example.com/a?b=c")

    def test_credential_assignments_keep_key_name(self) -> None:
        self.assertEqual(redact_text("api_key=abc123 other"), "api_key=" + REDACTED + " other")
        self.assertEqual(redact_text('password: "s3cret";'), 'password: "' + REDACTED + '";')
        self.assertEqual(redact_text("X-Token=zzz"), "X-Token=" + REDACTED)

    def test_assignment_key_inside_word_is_not_matched(self) -> None:
        self.assertEqual(redact_text("mytoken=abc"), "mytoken=abc")

    def test_email_addresses_are_redacted(self) -> None:
        self.assertEqual(redact_text("user jane.doe+x@mail.example.org logged in"), "user " + EMAIL_REDACTED + " logged in")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("GET /health 200 in 3ms"), "GET /health 200 in 3ms")

    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text("a " + BEARER + " b " + SK_KEY + " c@d.io password=pw")
        self.assertEqual(redact_text(once), once)

    def test_non_string_text_is_type_error(self) -> None:
        for bad in (None, 1, b"bytes", ["x"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_happy_path_redacts_nested_strings_and_reports_pointers(self) -> None:
        result = redact_record(
            {
                "msg": "login " + BEARER,
                "meta": {"user": "jane@example.com", "tags": ["ok", SK_KEY]},
            }
        )
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result.record["msg"], "login Bearer " + REDACTED)
        self.assertEqual(result.record["meta"], {"user": EMAIL_REDACTED, "tags": ["ok", REDACTED]})
        self.assertEqual(
            result.redactions,
            (
                Redaction("/meta/tags/1", "api-key-shape"),
                Redaction("/meta/user", "email-address"),
                Redaction("/msg", "bearer-token"),
            ),
        )
        self.assertEqual(result.count, 3)

    def test_secret_named_fields_are_fully_redacted(self) -> None:
        result = redact_record({"apiKey": "abc", "Password": 1234, "session_token": "x", "level": "info"})
        self.assertEqual(
            result.record,
            {"apiKey": REDACTED, "Password": REDACTED, "session_token": REDACTED, "level": "info"},
        )
        self.assertEqual(
            [r.pointer for r in result.redactions],
            ["/Password", "/apiKey", "/session_token"],
        )
        self.assertTrue(all(r.rule == "secret-field" for r in result.redactions))

    def test_secret_named_container_is_recursed_not_replaced(self) -> None:
        result = redact_record({"secrets": {"inner": "ok"}, "tokens": [{"a": "b@c.io"}]})
        self.assertEqual(result.record["secrets"], {"inner": "ok"})
        self.assertEqual(result.record["tokens"], [{"a": EMAIL_REDACTED}])

    def test_null_under_secret_key_stays_null(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertEqual(result.redactions, ())

    def test_clean_record_has_no_redactions(self) -> None:
        record = {"event": "start", "n": 3, "ok": True, "ratio": 0.5, "items": [1, None]}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.redactions, ())
        self.assertEqual(result.count, 0)

    def test_empty_record_is_valid(self) -> None:
        result = redact_record({})
        self.assertEqual(result.record, {})
        self.assertEqual(result.redactions, ())

    def test_input_record_is_not_mutated(self) -> None:
        record = {"msg": BEARER, "nested": {"k": ["a@b.io"]}}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_output_keys_are_sorted_and_deterministic(self) -> None:
        record = {"z": "1", "a": {"y": "2", "b": "3"}, "m": "4"}
        first = redact_record(record)
        second = redact_record(dict(reversed(list(record.items()))))
        self.assertEqual(list(first.record), ["a", "m", "z"])
        self.assertEqual(list(first.record["a"]), ["b", "y"])
        self.assertEqual(first, second)

    def test_pointer_escapes_slash_and_tilde(self) -> None:
        result = redact_record({"a/b~c": {"x": "u@v.io"}})
        self.assertEqual(result.redactions, (Redaction("/a~1b~0c/x", "email-address"),))

    def test_list_index_in_pointer(self) -> None:
        result = redact_record({"rows": ["ok", "ok", AWS_KEY]})
        self.assertEqual(result.redactions, (Redaction("/rows/2", "api-key-shape"),))

    def test_multiple_rules_on_one_string_each_reported(self) -> None:
        result = redact_record({"msg": "u@v.io " + AWS_KEY})
        self.assertEqual(
            result.redactions,
            (Redaction("/msg", "api-key-shape"), Redaction("/msg", "email-address")),
        )

    def test_boundary_nesting_depth_is_accepted(self) -> None:
        # Record values sit at depth 1, so MAX_DEPTH - 1 wrapping lists put the leaf at MAX_DEPTH.
        value: object = BEARER
        for _ in range(MAX_DEPTH - 1):
            value = [value]
        result = redact_record({"deep": value})
        self.assertEqual(result.redactions, (Redaction("/deep" + "/0" * (MAX_DEPTH - 1), "bearer-token"),))

    def test_nesting_one_past_boundary_is_rejected(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH):
            value = [value]
        with self.assertRaises(LogRedactError):
            redact_record({"deep": value})

    def test_nesting_far_beyond_limit_is_rejected(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH * 4):
            value = [value]
        with self.assertRaises(LogRedactError):
            redact_record({"deep": value})

    def test_self_referencing_list_is_rejected_by_depth_limit(self) -> None:
        cycle: list[object] = []
        cycle.append(cycle)
        with self.assertRaises(LogRedactError):
            redact_record({"loop": cycle})

    def test_non_mapping_record_is_type_error(self) -> None:
        for bad in (None, [], "text", 3, [("a", 1)]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_non_string_key_in_nested_object_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"outer": {(1, 2): "x"}})  # type: ignore[dict-item]

    def test_unsupported_value_type_is_type_error(self) -> None:
        for bad in (set(), {1}, b"bytes", object(), (1, 2)):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record({"v": bad})  # type: ignore[dict-item]

    def test_list_holding_unhashable_value_is_handled(self) -> None:
        result = redact_record({"v": [[1, 2], {"k": "x"}]})
        self.assertEqual(result.record, {"v": [[1, 2], {"k": "x"}]})

    def test_non_finite_float_is_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record({"v": bad})

    def test_non_finite_float_in_nested_list_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"v": [1.0, float("nan")]})

    def test_huge_int_passes_through_without_conversion(self) -> None:
        big = 10**400
        result = redact_record({"n": big, "neg": -big})
        self.assertEqual(result.record, {"n": big, "neg": -big})

    def test_bool_and_none_values_pass_through(self) -> None:
        result = redact_record({"t": True, "f": False, "n": None})
        self.assertEqual(result.record, {"t": True, "f": False, "n": None})

    def test_redaction_result_is_frozen(self) -> None:
        result = redact_record({"a": "b"})
        with self.assertRaises(AttributeError):
            result.record = {}  # type: ignore[misc]
        with self.assertRaises(AttributeError):
            Redaction("/a", "x").rule = "y"  # type: ignore[misc]


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path_returns_compact_sorted_redacted_json(self) -> None:
        line = json.dumps({"msg": "u@v.io", "b": 1, "a": BEARER})
        self.assertEqual(
            redact_json_line(line),
            '{"a":"Bearer [REDACTED]","b":1,"msg":"[REDACTED_EMAIL]"}',
        )

    def test_unicode_is_kept_unescaped(self) -> None:
        self.assertEqual(redact_json_line('{"m":"héllo"}'), '{"m":"héllo"}')

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_output_is_stable_for_equivalent_input(self) -> None:
        a = redact_json_line('{"x":1,"y":"a@b.io"}')
        b = redact_json_line('{"y":"a@b.io","x":1}')
        self.assertEqual(a, b)

    def test_malformed_json_is_log_redact_error(self) -> None:
        for bad in ("{", "", "not json", '{"a":}'):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_nan_constant_in_json_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v":NaN}')

    def test_non_object_json_is_rejected(self) -> None:
        for bad in ("[1,2]", '"text"', "3", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_non_str_line_is_type_error(self) -> None:
        for bad in (None, b"{}", {"a": 1}, 1):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)  # type: ignore[arg-type]

    def test_error_class_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


if __name__ == "__main__":
    unittest.main()
