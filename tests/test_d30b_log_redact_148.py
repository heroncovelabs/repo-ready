import json
import unittest
from collections import OrderedDict

from repo_ready.d30b_log_redact_148 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionResult,
    redact_json_line,
    redact_json_lines,
    redact_record,
    redact_text,
)

# Credential-shaped values are assembled at run time so no literal token appears in source.
AWS_KEY = "AKIA" + "A" * 16
GH_TOKEN = "ghp_" + "a" * 36
SK_KEY = "sk-" + "b" * 24
SLACK = "xox" + "b" + "-" + "1" * 12


class TestRedactText(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), RedactionResult(text="", replacements=0))

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("request ok in 12ms").replacements, 0)

    def test_bearer_token_is_redacted_and_scheme_kept(self) -> None:
        result = redact_text("Authorization: Bearer abc.def-123_~+/=")
        self.assertEqual(result.text, f"Authorization: Bearer {REDACTED}")
        self.assertEqual(result.replacements, 1)

    def test_bearer_match_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer xyz123").text, f"bearer {REDACTED}")

    def test_aws_access_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"id={AWS_KEY} ok").text, f"id={REDACTED} ok")
        self.assertNotIn(AWS_KEY, redact_text(f"key {AWS_KEY}").text)

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"push with {GH_TOKEN}").text, f"push with {REDACTED}")

    def test_sk_style_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"model {SK_KEY}").text, f"model {REDACTED}")

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"hook {SLACK}").text, f"hook {REDACTED}")

    def test_token_shape_inside_word_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("task-" + "x" * 20).replacements, 0)

    def test_url_password_is_redacted_and_user_kept(self) -> None:
        result = redact_text("connect https://alice:hunter2@db.local/x")
        self.assertEqual(result.text, f"connect https://alice:{REDACTED}@db.local/x")

    def test_url_without_password_is_unchanged(self) -> None:
        self.assertEqual(redact_text("see https://db.local/x").replacements, 0)

    def test_key_value_secret_is_redacted(self) -> None:
        self.assertEqual(redact_text("api_key=abc123 next").text, f"api_key={REDACTED} next")

    def test_quoted_json_style_secret_is_redacted(self) -> None:
        self.assertEqual(redact_text('"password": "s3cret"').text, f'"password": "{REDACTED}"')

    def test_key_value_secret_stops_at_separator(self) -> None:
        self.assertEqual(redact_text("token=abc&user=bob").text, f"token={REDACTED}&user=bob")

    def test_key_value_requires_whole_key_name(self) -> None:
        self.assertEqual(redact_text("monkey=banana").replacements, 0)

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail bob.smith+x@example.co.uk now").text, f"mail {REDACTED} now")

    def test_multiple_patterns_counted(self) -> None:
        result = redact_text("a@b.io password=x Bearer tok")
        self.assertEqual(result.replacements, 3)
        self.assertNotIn("a@b.io", result.text)

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text("Bearer abc password=pw bob@ex.com").text
        self.assertEqual(redact_text(once).text, once)

    def test_non_str_text_is_type_error(self) -> None:
        for bad in (None, b"bytes", 3, ["x"], {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_empty_record_gives_empty_dict(self) -> None:
        self.assertEqual(redact_record({}), {})

    def test_keys_are_sorted_in_output(self) -> None:
        self.assertEqual(list(redact_record({"b": 1, "a": 2})), ["a", "b"])

    def test_input_mapping_is_not_mutated(self) -> None:
        record = {"msg": "password=pw"}
        redact_record(record)
        self.assertEqual(record, {"msg": "password=pw"})

    def test_secret_named_field_is_fully_redacted(self) -> None:
        out = redact_record({"api_key": "anything", "clientSecret": 12345, "authorization": ["x"]})
        self.assertEqual(out, {"api_key": REDACTED, "authorization": REDACTED, "clientSecret": REDACTED})

    def test_none_secret_field_stays_none(self) -> None:
        self.assertEqual(redact_record({"token": None}), {"token": None})

    def test_non_secret_name_with_similar_letters_is_kept(self) -> None:
        self.assertEqual(redact_record({"max_tokens": 5}), {"max_tokens": 5})

    def test_nested_structures_are_redacted(self) -> None:
        out = redact_record({"outer": {"msg": "Bearer tok1"}, "items": ["mail a@b.io", 2, None, True]})
        self.assertEqual(
            out,
            {"items": [f"mail {REDACTED}", 2, None, True], "outer": {"msg": f"Bearer {REDACTED}"}},
        )

    def test_tuples_become_lists(self) -> None:
        self.assertEqual(redact_record({"t": ("a", 1)}), {"t": ["a", 1]})

    def test_float_and_large_int_values_pass_through(self) -> None:
        big = 10**5000
        self.assertEqual(redact_record({"f": 1.5, "i": big})["i"], big)
        self.assertEqual(redact_record({"f": 1.5})["f"], 1.5)

    def test_ordered_dict_input_is_accepted(self) -> None:
        self.assertEqual(redact_record(OrderedDict([("z", "x"), ("a", "y")])), {"a": "y", "z": "x"})

    def test_non_mapping_record_is_type_error(self) -> None:
        for bad in (None, [], "text", 1, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_type_is_type_error(self) -> None:
        for bad in (set(), object(), b"raw", {1, 2}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": bad})  # type: ignore[dict-item]

    def test_nested_non_str_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"outer": {2: "x"}})  # type: ignore[dict-item]

    def test_non_finite_float_is_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"v": bad})

    def test_depth_at_limit_is_accepted(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        redact_record(record)

    def test_depth_over_limit_is_rejected(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 5):
            node["n"] = {}
            node = node["n"]
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_cycle_is_rejected_by_depth_limit(self) -> None:
        cyclic: dict = {}
        cyclic["self"] = cyclic
        with self.assertRaises(LogRedactError):
            redact_record(cyclic)


class TestRedactJsonLine(unittest.TestCase):
    def test_output_is_canonical_and_redacted(self) -> None:
        line = '{"msg": "password=pw", "z": 1, "a": {"api_key": "k"}}'
        self.assertEqual(
            redact_json_line(line),
            '{"a":{"api_key":"[REDACTED]"},"msg":"password=[REDACTED]","z":1}',
        )

    def test_output_is_stable_for_equivalent_input(self) -> None:
        self.assertEqual(redact_json_line('{"a":1,"b":2}'), redact_json_line('{"b":2,"a":1}'))

    def test_unicode_is_kept_unescaped(self) -> None:
        self.assertEqual(redact_json_line('{"m":"héllo"}'), '{"m":"héllo"}')

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_malformed_json_is_rejected(self) -> None:
        for bad in ("", "   ", "{", '{"a":}', "not json"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_object_top_level_is_rejected(self) -> None:
        for bad in ("[]", '"text"', "1", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_finite_json_numbers_are_rejected(self) -> None:
        for bad in ('{"v": NaN}', '{"v": Infinity}', '{"v": -Infinity}'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_oversized_json_integer_is_rejected_cleanly(self) -> None:
        line = '{"v": ' + "9" * 5000 + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_non_str_line_is_type_error(self) -> None:
        for bad in (None, b"{}", 1, {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]

    def test_deep_json_is_rejected_cleanly(self) -> None:
        line = "[" * 5000 + "]" * 5000
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": ' + line + "}")


class TestRedactJsonLines(unittest.TestCase):
    def test_empty_sequence_gives_empty_list(self) -> None:
        self.assertEqual(redact_json_lines([]), [])

    def test_tuple_input_is_accepted(self) -> None:
        self.assertEqual(redact_json_lines(('{"b":1}', '{"a":"Bearer t"}')), ['{"b":1}', '{"a":"Bearer [REDACTED]"}'])

    def test_order_of_lines_is_preserved(self) -> None:
        lines = ['{"n":2}', '{"n":1}']
        self.assertEqual(redact_json_lines(lines), ['{"n":2}', '{"n":1}'])

    def test_malformed_line_reports_index(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "line 1"):
            redact_json_lines(['{"ok":1}', "{bad"])

    def test_string_instead_of_sequence_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_lines('{"a":1}')  # type: ignore[arg-type]

    def test_non_sequence_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_lines(None)  # type: ignore[arg-type]

    def test_non_str_item_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_lines(['{"a":1}', 5])  # type: ignore[list-item]

    def test_round_trip_is_valid_json(self) -> None:
        out = redact_json_lines(['{"m":"mail a@b.io"}'])
        self.assertEqual(json.loads(out[0]), {"m": f"mail {REDACTED}"})


if __name__ == "__main__":
    unittest.main()
