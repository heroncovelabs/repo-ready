import json
import math
import unittest

from repo_ready.d29a_log_redact_188 import (
    CATEGORIES,
    MAX_DEPTH,
    RedactedLog,
    RedactedRecord,
    redact_jsonl,
    redact_record,
    redact_text,
)

# Credential-shaped values are assembled at run time so no literal token appears in source.
BEARER = "eyJ" + "h" * 12 + ".payload.sig"
SK_KEY = "sk" + "-" + "a" * 20
GH_TOKEN = "gh" + "p" + "_" + "A" * 36
SLACK_TOKEN = "xox" + "b" + "-" + "1" * 12
AWS_KEY = "AK" + "IA" + "0" * 16
EMAIL = "jane.doe" + "@" + "example.com"


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_replaced_and_keyword_kept(self) -> None:
        out = redact_text(f"Authorization sent: Bearer {BEARER}")
        self.assertEqual(out, "Authorization sent: Bearer [REDACTED:bearer_token]")
        self.assertNotIn(BEARER, out)

    def test_bearer_match_is_case_insensitive(self) -> None:
        out = redact_text("header=bearer abc123==")
        self.assertEqual(out, "header=bearer [REDACTED:bearer_token]")

    def test_key_value_secret_with_equals(self) -> None:
        out = redact_text("connect api_key=abc123 retries=3")
        self.assertEqual(out, "connect api_key=[REDACTED:api_key] retries=3")

    def test_key_value_secret_with_colon_and_quotes(self) -> None:
        out = redact_text('{"password": "hunter2", "user": "bob"}')
        self.assertEqual(out, '{"password": "[REDACTED:credential_value]", "user": "bob"}')

    def test_access_token_is_classified_as_api_key(self) -> None:
        out = redact_text("access_token=xyz")
        self.assertEqual(out, "access_token=[REDACTED:api_key]")

    def test_token_word_inside_longer_name_is_not_matched(self) -> None:
        self.assertEqual(redact_text("max_tokens=5"), "max_tokens=5")

    def test_token_shapes_are_redacted(self) -> None:
        for token in (SK_KEY, GH_TOKEN, SLACK_TOKEN, AWS_KEY):
            with self.subTest(token=token[:6]):
                out = redact_text(f"got {token} from upstream")
                self.assertEqual(out, "got [REDACTED:api_key] from upstream")

    def test_short_sk_prefix_is_not_a_token(self) -> None:
        self.assertEqual(redact_text("task-42 and " + "sk" + "-short"), "task-42 and " + "sk" + "-short")

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"user {EMAIL} logged in"), "user [REDACTED:email] logged in")

    def test_url_credentials_are_redacted_but_host_kept(self) -> None:
        out = redact_text("postgres://admin:s3cret@db.internal:5432/app")
        self.assertEqual(out, "postgres://[REDACTED:url_credential]@db.internal:5432/app")

    def test_plain_text_is_unchanged(self) -> None:
        text = "request finished in 12ms with status 200"
        self.assertEqual(redact_text(text), text)

    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"Bearer {BEARER} api_key=zzz {EMAIL} postgres://a:b@h")
        self.assertEqual(redact_text(once), once)

    def test_redaction_is_deterministic(self) -> None:
        text = f"{EMAIL} token={BEARER}"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"bytes", 5, ["a"], {"a": 1}):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_returns_redacted_record_dataclass(self) -> None:
        result = redact_record({"msg": "ok"})
        self.assertIsInstance(result, RedactedRecord)
        self.assertEqual(result.record, {"msg": "ok"})
        self.assertEqual(result.counts, ())

    def test_secret_named_keys_are_replaced_wholesale(self) -> None:
        result = redact_record({"password": "hunter2", "apiKey": 12345, "client_secret": "x"})
        self.assertEqual(
            result.record,
            {
                "password": "[REDACTED:secret_field]",
                "apiKey": "[REDACTED:secret_field]",
                "client_secret": "[REDACTED:secret_field]",
            },
        )
        self.assertEqual(result.counts, (("secret_field", 3),))

    def test_authorization_header_key_is_redacted(self) -> None:
        result = redact_record({"Authorization": f"Bearer {BEARER}"})
        self.assertEqual(result.record, {"Authorization": "[REDACTED:secret_field]"})

    def test_null_and_bool_under_secret_key_are_kept(self) -> None:
        result = redact_record({"token": None, "password_set": True})
        self.assertEqual(result.record, {"token": None, "password_set": True})

    def test_secret_container_recurses_and_redacts_all_scalars(self) -> None:
        result = redact_record({"credentials": {"user": "bob", "pass": "x"}, "items": [1, "y"]})
        self.assertEqual(
            result.record,
            {"credentials": {"user": "[REDACTED:secret_field]", "pass": "[REDACTED:secret_field]"}, "items": [1, "y"]},
        )

    def test_nested_strings_are_scanned(self) -> None:
        record = {"event": {"detail": f"mail {EMAIL}", "tags": [f"Bearer {BEARER}", "ok"]}}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"event": {"detail": "mail [REDACTED:email]", "tags": ["Bearer [REDACTED:bearer_token]", "ok"]}},
        )
        self.assertEqual(result.counts, (("bearer_token", 1), ("email", 1)))

    def test_counts_are_sorted_by_category(self) -> None:
        result = redact_record({"z": f"{EMAIL}", "a": SK_KEY, "m": "postgres://u:p@h"})
        names = [name for name, _ in result.counts]
        self.assertEqual(names, sorted(names))
        self.assertEqual(dict(result.counts), {"api_key": 1, "email": 1, "url_credential": 1})

    def test_key_order_is_preserved(self) -> None:
        record = {"b": 1, "a": 2, "c": {"y": 1, "x": 2}}
        self.assertEqual(list(redact_record(record).record), ["b", "a", "c"])
        self.assertEqual(list(redact_record(record).record["c"]), ["y", "x"])

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "p", "msg": EMAIL, "tags": ["a"]}
        before = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), before)

    def test_empty_record_is_valid(self) -> None:
        result = redact_record({})
        self.assertEqual(result.record, {})
        self.assertEqual(result.counts, ())

    def test_empty_list_and_empty_string_values_are_kept(self) -> None:
        result = redact_record({"items": [], "msg": "", "count": 0, "flag": False})
        self.assertEqual(result.record, {"items": [], "msg": "", "count": 0, "flag": False})

    def test_numeric_boundaries_are_kept(self) -> None:
        big = 10**30
        result = redact_record({"big": big, "neg": -0.0, "small": 1e-300, "max": 1.7976931348623157e308})
        self.assertEqual(result.record["big"], big)
        self.assertEqual(result.record["small"], 1e-300)

    def test_tuple_values_become_lists(self) -> None:
        self.assertEqual(redact_record({"t": (1, "a")}).record, {"t": [1, "a"]})

    def test_non_mapping_record_is_rejected(self) -> None:
        for bad in (None, [], "text", 3, ("a", 1)):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(TypeError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_key_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_type_is_rejected(self) -> None:
        for bad in (object(), {1, 2}, b"raw", 1 + 2j):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record({"v": bad})  # type: ignore[dict-item]

    def test_list_holding_list_is_rejected_cleanly(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"nested": [[1], {2}]})

    def test_non_finite_float_is_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_record({"v": bad})

    def test_cycle_is_rejected_by_depth_limit(self) -> None:
        cyclic: dict = {}
        cyclic["self"] = cyclic
        with self.assertRaises(ValueError):
            redact_record(cyclic)

    def test_depth_limit_boundary(self) -> None:
        ok: object = "leaf"
        for _ in range(MAX_DEPTH - 1):
            ok = {"n": ok}
        self.assertIsInstance(redact_record(ok), RedactedRecord)  # type: ignore[arg-type]

        too_deep: object = "leaf"
        for _ in range(MAX_DEPTH + 1):
            too_deep = {"n": too_deep}
        with self.assertRaises(ValueError):
            redact_record(too_deep)  # type: ignore[arg-type]

    def test_categories_constant_lists_every_emitted_category(self) -> None:
        result = redact_record({"password": "p", "a": f"Bearer {BEARER}", "b": EMAIL, "c": SK_KEY, "d": "https://u:p@h"})
        for name, _ in result.counts:
            self.assertIn(name, CATEGORIES)


class TestRedactJsonl(unittest.TestCase):
    def test_empty_document(self) -> None:
        result = redact_jsonl("")
        self.assertEqual(result, RedactedLog(text="", record_count=0, counts=()))

    def test_blank_lines_are_dropped(self) -> None:
        result = redact_jsonl('\n  \n{"a":1}\n\n')
        self.assertEqual(result.text, '{"a":1}\n')
        self.assertEqual(result.record_count, 1)

    def test_each_line_is_redacted(self) -> None:
        doc = "\n".join(
            [
                json.dumps({"msg": f"user {EMAIL}", "password": "p"}),
                json.dumps({"msg": "fine", "n": 2}),
            ]
        )
        result = redact_jsonl(doc)
        lines = result.text.splitlines()
        self.assertEqual(json.loads(lines[0]), {"msg": "user [REDACTED:email]", "password": "[REDACTED:secret_field]"})
        self.assertEqual(json.loads(lines[1]), {"msg": "fine", "n": 2})
        self.assertEqual(result.record_count, 2)
        self.assertEqual(result.counts, (("email", 1), ("secret_field", 1)))

    def test_output_is_deterministic(self) -> None:
        doc = '{"b":1,"a":"x"}\n'
        self.assertEqual(redact_jsonl(doc).text, redact_jsonl(doc).text)
        self.assertEqual(redact_jsonl(doc).text, '{"b":1,"a":"x"}\n')

    def test_unicode_is_kept_unescaped(self) -> None:
        self.assertEqual(redact_jsonl('{"m":"héllo"}\n').text, '{"m":"héllo"}\n')

    def test_malformed_json_names_line_number(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            redact_jsonl('{"a":1}\n{broken\n')
        self.assertIn("line 2", str(ctx.exception))

    def test_non_object_line_is_rejected(self) -> None:
        for bad in ("[1,2]", "42", '"text"', "null"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_jsonl(bad + "\n")

    def test_non_finite_constants_are_rejected(self) -> None:
        for bad in ('{"v":NaN}', '{"v":Infinity}', '{"v":-Infinity}'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_jsonl(bad + "\n")

    def test_overflowing_float_literal_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_jsonl('{"v":1e400}\n')

    def test_large_integer_literal_is_kept_exactly(self) -> None:
        digits = "9" * 40
        result = redact_jsonl('{"v":' + digits + "}\n")
        self.assertEqual(result.text, '{"v":' + digits + "}\n")

    def test_rejects_non_string_input(self) -> None:
        for bad in (None, b"{}", ["{}"], 1):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_jsonl(bad)  # type: ignore[arg-type]

    def test_error_in_record_reports_line_number(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            redact_jsonl('{"a":1}\n{"deep":' + "[" * (MAX_DEPTH + 5) + "]" * (MAX_DEPTH + 5) + "}\n")
        self.assertIn("line 2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
