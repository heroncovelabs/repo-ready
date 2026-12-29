import json
import re
import unittest

from repo_ready.d29a_log_redact_228 import (
    DEFAULT_RULES,
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionResult,
    RedactionRule,
    redact_json_line,
    redact_record,
    redact_text,
)

BEARER = "Bearer " + "a1B2c3D4" + "e5F6g7H8"
KEY = "k" * 4 + "9x" * 4
PASSWORD = "hunter" + "2x"
EMAIL = "jane.doe" + "@" + "example.org"


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_redacted_and_scheme_kept(self) -> None:
        self.assertEqual(redact_text("auth: " + BEARER), "auth: Bearer " + REDACTED)

    def test_bearer_match_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abcdefgh12"), "Bearer " + REDACTED)

    def test_api_key_assignment_keeps_key_name(self) -> None:
        self.assertEqual(redact_text("api_key=" + KEY), "api_key=" + REDACTED)

    def test_api_key_with_quotes_and_colon(self) -> None:
        self.assertEqual(redact_text('"apiKey": "' + KEY + '"'), '"apiKey": "' + REDACTED + '"')

    def test_x_api_key_header_style(self) -> None:
        self.assertEqual(redact_text("x-api-key: " + KEY), "x-api-key: " + REDACTED)

    def test_access_token_assignment(self) -> None:
        self.assertEqual(redact_text("access_token=" + KEY + "&x=1"), "access_token=" + REDACTED + "&x=1")

    def test_short_api_key_value_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("api_key=abc"), "api_key=abc")

    def test_credential_assignment(self) -> None:
        self.assertEqual(redact_text("password=" + PASSWORD + " user=bob"), "password=" + REDACTED + " user=bob")

    def test_secret_with_quotes(self) -> None:
        self.assertEqual(redact_text("secret='s3cr3t!'"), "secret='" + REDACTED + "'")

    def test_url_basic_auth_credentials(self) -> None:
        url = "https://user:" + PASSWORD + "@host.example/path"
        self.assertEqual(redact_text(url), "https://" + REDACTED + "@host.example/path")

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("contact " + EMAIL + "."), "contact [REDACTED_EMAIL].")

    def test_plain_text_is_unchanged(self) -> None:
        text = "service started on port 8080 in 42 ms"
        self.assertEqual(redact_text(text), text)

    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_none_rules_use_defaults(self) -> None:
        self.assertEqual(redact_text(EMAIL, None), redact_text(EMAIL, DEFAULT_RULES))

    def test_empty_rules_apply_nothing(self) -> None:
        self.assertEqual(redact_text(EMAIL, []), EMAIL)
        self.assertEqual(redact_text(EMAIL, ()), EMAIL)

    def test_custom_rule_is_applied_in_order(self) -> None:
        rule = RedactionRule("digits", re.compile(r"\d+"), "#")
        self.assertEqual(redact_text("a1b22", [rule]), "a#b#")

    def test_redaction_is_deterministic(self) -> None:
        text = BEARER + " " + EMAIL + " password=" + PASSWORD
        self.assertEqual(redact_text(text), redact_text(text))

    def test_text_rejects_non_string(self) -> None:
        for bad in (None, 1, b"bytes", ["x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]

    def test_rules_reject_non_sequence(self) -> None:
        with self.assertRaises(TypeError):
            redact_text("x", "not-a-list")  # type: ignore[arg-type]

    def test_rules_reject_wrong_element_type(self) -> None:
        with self.assertRaises(TypeError):
            redact_text("x", [["nested", "list"]])  # type: ignore[list-item]


class TestRedactionRule(unittest.TestCase):
    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            RedactionRule("  ", re.compile("x"), "y")

    def test_non_string_name_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            RedactionRule(["name"], re.compile("x"), "y")  # type: ignore[arg-type]

    def test_pattern_must_be_compiled(self) -> None:
        with self.assertRaises(TypeError):
            RedactionRule("r", "x", "y")  # type: ignore[arg-type]

    def test_replacement_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            RedactionRule("r", re.compile("x"), None)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_nested_strings_are_redacted(self) -> None:
        record = {"msg": "login " + EMAIL, "ctx": {"hdr": BEARER}, "items": ["ok", "api_key=" + KEY]}
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(
            result.record,
            {
                "msg": "login [REDACTED_EMAIL]",
                "ctx": {"hdr": "Bearer " + REDACTED},
                "items": ["ok", "api_key=" + REDACTED],
            },
        )

    def test_sensitive_keys_replace_value_regardless_of_content(self) -> None:
        result = redact_record({"password": "plain", "Authorization": "Basic abc", "api-key": 12345})
        self.assertEqual(result.record, {"password": REDACTED, "Authorization": REDACTED, "api-key": REDACTED})
        self.assertEqual(result.hits, (("sensitive_key", 3),))

    def test_sensitive_key_with_nested_mapping_is_replaced_whole(self) -> None:
        result = redact_record({"credentials": {"user": "bob"}})
        self.assertEqual(result.record, {"credentials": REDACTED})

    def test_sensitive_key_with_none_stays_none(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertEqual(result.hits, ())

    def test_non_sensitive_scalars_pass_through(self) -> None:
        record = {"n": 3, "f": 1.5, "b": True, "z": None, "big": 10**30}
        self.assertEqual(redact_record(record).record, record)

    def test_hits_are_sorted_by_rule_name_and_totalled(self) -> None:
        result = redact_record({"a": EMAIL + " " + EMAIL, "b": "password=" + PASSWORD})
        self.assertEqual(result.hits, (("credential", 1), ("email", 2)))
        self.assertEqual(result.total, 3)

    def test_clean_record_has_no_hits(self) -> None:
        result = redact_record({"a": "hello"})
        self.assertEqual(result.hits, ())
        self.assertEqual(result.total, 0)

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result.record, {})
        self.assertEqual(result.total, 0)

    def test_input_is_not_mutated(self) -> None:
        record = {"a": {"b": EMAIL}, "items": [EMAIL]}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_tuples_are_treated_as_arrays(self) -> None:
        self.assertEqual(redact_record({"t": (EMAIL,)}).record, {"t": ["[REDACTED_EMAIL]"]})

    def test_empty_rules_keep_strings_but_still_redact_sensitive_keys(self) -> None:
        result = redact_record({"msg": EMAIL, "token": "x"}, rules=())
        self.assertEqual(result.record, {"msg": EMAIL, "token": REDACTED})

    def test_depth_limit_is_inclusive(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        self.assertEqual(redact_record(record).record, record)

    def test_depth_over_limit_rejected(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 1):
            node["n"] = {}
            node = node["n"]
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_cyclic_record_rejected(self) -> None:
        record: dict = {}
        record["self"] = record
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_record_must_be_mapping(self) -> None:
        for bad in (None, [], "text", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_non_string_nested_key_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"a": {(1, 2): "x"}})  # type: ignore[dict-item]

    def test_non_finite_float_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"v": bad})

    def test_unsupported_value_type_rejected(self) -> None:
        for bad in (set(), {1}, object(), b"bytes"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"v": bad})

    def test_unsupported_value_inside_list_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"v": [["ok"], {"x"}]})

    def test_rules_argument_is_validated(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"a": "b"}, rules="bad")  # type: ignore[arg-type]


class TestRedactJsonLine(unittest.TestCase):
    def test_line_is_redacted_and_canonical(self) -> None:
        line = '{"zeta": 1, "alpha": "' + EMAIL + '", "auth": "x"}'
        self.assertEqual(
            redact_json_line(line),
            '{"alpha":"[REDACTED_EMAIL]","auth":"[REDACTED]","zeta":1}',
        )

    def test_same_record_with_different_key_order_gives_same_output(self) -> None:
        a = redact_json_line('{"a": 1, "b": 2}')
        b = redact_json_line('{"b": 2, "a": 1}')
        self.assertEqual(a, b)

    def test_unicode_is_escaped_consistently(self) -> None:
        self.assertEqual(redact_json_line('{"m": "é"}'), '{"m":"\\u00e9"}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_surrounding_whitespace_is_accepted(self) -> None:
        self.assertEqual(redact_json_line('  {"a": 1}\n'), '{"a":1}')

    def test_custom_rules_are_used(self) -> None:
        self.assertEqual(redact_json_line('{"m": "abc"}', rules=()), '{"m":"abc"}')

    def test_malformed_json_rejected(self) -> None:
        for bad in ("", "{", "not json", '{"a": 1} trailing', "{'a': 1}"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_object_json_rejected(self) -> None:
        for bad in ("[]", '"text"', "3", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_nan_constant_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": NaN}')

    def test_infinity_constant_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": Infinity}')

    def test_huge_integer_literal_is_a_redact_error(self) -> None:
        line = '{"v": ' + "9" * 5000 + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_line_must_be_string(self) -> None:
        for bad in (None, b"{}", {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]

    def test_invalid_rules_rejected_before_parsing(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_line("{}", rules=object())  # type: ignore[arg-type]

    def test_deeply_nested_json_is_a_redact_error(self) -> None:
        line = "[" * 5000 + "]" * 5000
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": ' + line + "}")


if __name__ == "__main__":
    unittest.main()
