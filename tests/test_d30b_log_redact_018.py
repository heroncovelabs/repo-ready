import json
import unittest

from repo_ready.d30b_log_redact_018 import (
    MAX_DEPTH,
    REDACTED,
    REDACTED_EMAIL,
    RecordRedaction,
    RedactionError,
    TextRedaction,
    redact_json_line,
    redact_record,
    redact_records,
    redact_text,
)

# Credential-shaped values are assembled at run time so no literal token appears in source.
GH_TOKEN = "ghp" + "_" + "A" * 36
SLACK_TOKEN = "xox" + "b-" + "1" * 12
SK_TOKEN = "sk" + "-" + "Z" * 20
AWS_KEY = "AKIA" + "0123456789ABCDEF"


class TestRedactTextHappy(unittest.TestCase):
    def test_bearer_token_is_redacted_and_keeps_scheme(self) -> None:
        result = redact_text("Authorization: Bearer abc.def-123_xyz")
        self.assertEqual(result.text, f"Authorization: Bearer {REDACTED}")
        self.assertEqual(result.rules, ("bearer_token",))

    def test_bearer_scheme_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abcdefgh12").text, f"bearer {REDACTED}")

    def test_url_userinfo_password_is_redacted(self) -> None:
        result = redact_text("https://user:pw@example.org/path")
        self.assertEqual(result.text, f"https://{REDACTED}@example.org/path")
        self.assertIn("url_userinfo", result.rules)

    def test_url_without_password_is_untouched(self) -> None:
        self.assertEqual(redact_text("https://example.org/x").text, "https://example.org/x")

    def test_aws_access_key_id_is_redacted(self) -> None:
        result = redact_text(f"key {AWS_KEY} end")
        self.assertEqual(result.text, f"key {REDACTED} end")
        self.assertEqual(result.rules, ("aws_access_key_id",))

    def test_prefixed_tokens_are_redacted(self) -> None:
        for token in (GH_TOKEN, SLACK_TOKEN, SK_TOKEN):
            with self.subTest(token=token[:4]):
                result = redact_text(f"value {token} done")
                self.assertEqual(result.text, f"value {REDACTED} done")
                self.assertEqual(result.rules, ("prefixed_token",))

    def test_key_value_assignments_are_redacted(self) -> None:
        for line in ("password=hunter2", "api_key: abc123", "access-token=zzz", "secret=s3cr3t"):
            with self.subTest(line=line):
                result = redact_text(line)
                self.assertTrue(result.text.endswith(REDACTED), result.text)
                self.assertEqual(result.rules, ("credential_assignment",))

    def test_quoted_json_style_assignment_keeps_quotes(self) -> None:
        self.assertEqual(
            redact_text('{"password": "hunter2"}').text,
            f'{{"password": "{REDACTED}"}}',
        )

    def test_email_is_redacted(self) -> None:
        result = redact_text("contact ops.team+1@example.co.uk now")
        self.assertEqual(result.text, f"contact {REDACTED_EMAIL} now")
        self.assertEqual(result.rules, ("email",))

    def test_multiple_rules_report_sorted_unique_names(self) -> None:
        text = f"Bearer {'x' * 10} a@b.io {SK_TOKEN} {SK_TOKEN}"
        result = redact_text(text)
        self.assertEqual(result.rules, ("bearer_token", "email", "prefixed_token"))
        self.assertIsInstance(result, TextRedaction)

    def test_redaction_is_idempotent(self) -> None:
        text = f"Bearer {'q' * 12} x@y.com password=abc {SK_TOKEN}"
        once = redact_text(text).text
        self.assertEqual(redact_text(once).text, once)

    def test_clean_text_is_unchanged_with_no_rules(self) -> None:
        result = redact_text("GET /health 200 in 3ms")
        self.assertEqual(result, TextRedaction("GET /health 200 in 3ms", ()))


class TestRedactTextEdgeCases(unittest.TestCase):
    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), TextRedaction("", ()))

    def test_short_bearer_value_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("Bearer abc").text, "Bearer abc")

    def test_word_containing_sk_is_not_a_token(self) -> None:
        self.assertEqual(redact_text("basket_setup").text, "basket_setup")

    def test_trailing_newline_is_preserved(self) -> None:
        self.assertEqual(redact_text("password=x\n").text, f"password={REDACTED}\n")

    def test_bearer_without_value_is_untouched(self) -> None:
        self.assertEqual(redact_text("Bearer ").text, "Bearer ")

    def test_non_ascii_text_passes_through(self) -> None:
        self.assertEqual(redact_text("héllo wörld ✓").text, "héllo wörld ✓")


class TestRedactTextErrors(unittest.TestCase):
    def test_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(None)  # type: ignore[arg-type]

    def test_bytes_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(b"password=x")  # type: ignore[arg-type]

    def test_list_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(["password=x"])  # type: ignore[arg-type]

    def test_int_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(5)  # type: ignore[arg-type]


class TestRedactRecordHappy(unittest.TestCase):
    def test_nested_strings_are_redacted(self) -> None:
        result = redact_record({"msg": "login a@b.io", "ctx": {"hdr": "Bearer " + "k" * 10}})
        self.assertEqual(result.record, {"ctx": {"hdr": f"Bearer {REDACTED}"}, "msg": f"login {REDACTED_EMAIL}"})
        self.assertEqual(result.rules, ("bearer_token", "email"))
        self.assertIsInstance(result, RecordRedaction)

    def test_sensitive_keys_are_replaced_entirely(self) -> None:
        result = redact_record({"Authorization": "Basic x", "api-key": 12345, "user": "ann"})
        self.assertEqual(result.record, {"Authorization": REDACTED, "api-key": REDACTED, "user": "ann"})
        self.assertIn("sensitive_key", result.rules)

    def test_sensitive_key_with_nested_value_is_replaced_whole(self) -> None:
        result = redact_record({"credentials": {"user": "a", "pw": "b"}})
        self.assertEqual(result.record, {"credentials": REDACTED})

    def test_sensitive_key_with_none_value_is_redacted(self) -> None:
        self.assertEqual(redact_record({"token": None}).record, {"token": REDACTED})

    def test_keys_are_sorted_in_output(self) -> None:
        result = redact_record({"z": 1, "a": 2, "m": {"y": 0, "b": 1}})
        self.assertEqual(list(result.record), ["a", "m", "z"])
        self.assertEqual(list(result.record["m"]), ["b", "y"])  # type: ignore[index]

    def test_lists_and_tuples_become_lists(self) -> None:
        result = redact_record({"items": ("a@b.io", ["x", None, True])})
        self.assertEqual(result.record, {"items": [REDACTED_EMAIL, ["x", None, True]]})

    def test_scalars_pass_through_unchanged(self) -> None:
        record = {"i": 10**30, "f": 1.5, "b": False, "n": None, "s": "ok"}
        self.assertEqual(redact_record(record).record, record)

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RecordRedaction({}, ()))

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "x", "nested": {"msg": "a@b.io"}}
        redact_record(record)
        self.assertEqual(record, {"password": "x", "nested": {"msg": "a@b.io"}})

    def test_key_with_secret_text_is_redacted(self) -> None:
        self.assertEqual(redact_record({"a@b.io": 1}).record, {REDACTED_EMAIL: 1})

    def test_depth_at_limit_is_allowed(self) -> None:
        record: dict = {}
        cursor = record
        for _ in range(MAX_DEPTH - 1):
            cursor["n"] = {}
            cursor = cursor["n"]
        self.assertEqual(redact_record(record).rules, ())


class TestRedactRecordErrors(unittest.TestCase):
    def test_non_mapping_record_is_rejected(self) -> None:
        for bad in (None, [], "x", 3, ("a",)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_mixed_key_types_are_rejected_before_sorting(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"a": 1, 2: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_type_is_rejected(self) -> None:
        for bad in (b"raw", {1, 2}, object()):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record({"v": bad})  # type: ignore[dict-item]

    def test_unsupported_value_inside_list_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"v": [1, {2}]})  # type: ignore[list-item]

    def test_nan_is_rejected(self) -> None:
        with self.assertRaises(RedactionError):
            redact_record({"v": float("nan")})

    def test_infinity_is_rejected(self) -> None:
        with self.assertRaises(RedactionError):
            redact_record({"v": float("-inf")})

    def test_depth_over_limit_is_rejected(self) -> None:
        record: dict = {}
        cursor = record
        for _ in range(MAX_DEPTH + 2):
            cursor["n"] = {}
            cursor = cursor["n"]
        with self.assertRaises(RedactionError):
            redact_record(record)

    def test_self_referencing_record_is_rejected(self) -> None:
        record: dict = {}
        record["self"] = record
        with self.assertRaises(RedactionError):
            redact_record(record)

    def test_keys_colliding_after_redaction_are_rejected(self) -> None:
        with self.assertRaises(RedactionError):
            redact_record({"a@b.io": 1, "c@d.io": 2})


class TestRedactRecords(unittest.TestCase):
    def test_order_is_preserved(self) -> None:
        out = redact_records([{"n": 1}, {"n": 2}, {"n": 3}])
        self.assertEqual([r.record["n"] for r in out], [1, 2, 3])

    def test_tuple_input_is_accepted(self) -> None:
        self.assertEqual(len(redact_records(({"a": 1},))), 1)

    def test_empty_list_gives_empty_list(self) -> None:
        self.assertEqual(redact_records([]), [])

    def test_each_record_is_redacted(self) -> None:
        out = redact_records([{"p": "password=x"}, {"e": "a@b.io"}])
        self.assertEqual(out[0].rules, ("credential_assignment",))
        self.assertEqual(out[1].rules, ("email",))

    def test_non_list_input_is_rejected(self) -> None:
        for bad in ({"a": 1}, "abc", None, 4, ({"a": 1} for _ in range(1))):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_records(bad)  # type: ignore[arg-type]

    def test_bad_item_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_records([{"a": 1}, "not-a-record"])  # type: ignore[list-item]


class TestRedactJsonLine(unittest.TestCase):
    def test_output_is_canonical_sorted_compact_json(self) -> None:
        line = '{"b": 1, "a": {"password": "x", "msg": "hi a@b.io"}}'
        self.assertEqual(
            redact_json_line(line),
            '{"a":{"msg":"hi [REDACTED_EMAIL]","password":"[REDACTED]"},"b":1}',
        )

    def test_output_is_valid_json(self) -> None:
        out = redact_json_line('{"authorization": "Bearer ' + "t" * 10 + '"}')
        self.assertEqual(json.loads(out), {"authorization": REDACTED})

    def test_trailing_newline_is_accepted(self) -> None:
        self.assertEqual(redact_json_line('{"a":1}\n'), '{"a":1}')

    def test_unicode_is_escaped_ascii(self) -> None:
        self.assertEqual(redact_json_line('{"m":"é"}'), '{"m":"\\u00e9"}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_empty_line_is_rejected(self) -> None:
        for bad in ("", "   ", "\n"):
            with self.subTest(bad=bad):
                with self.assertRaises(RedactionError):
                    redact_json_line(bad)

    def test_malformed_json_is_rejected(self) -> None:
        for bad in ('{"a":', "{a:1}", "not json"):
            with self.subTest(bad=bad):
                with self.assertRaises(RedactionError):
                    redact_json_line(bad)

    def test_non_object_json_is_rejected(self) -> None:
        for bad in ("[1,2]", '"str"', "42", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(RedactionError):
                    redact_json_line(bad)

    def test_nan_constant_is_rejected(self) -> None:
        with self.assertRaises(RedactionError):
            redact_json_line('{"v": NaN}')

    def test_infinity_constant_is_rejected(self) -> None:
        with self.assertRaises(RedactionError):
            redact_json_line('{"v": Infinity}')

    def test_deep_json_is_rejected_not_crashing(self) -> None:
        with self.assertRaises(RedactionError):
            redact_json_line("[" * 100000 + "]" * 100000)

    def test_non_str_line_is_rejected(self) -> None:
        for bad in (None, b'{"a":1}', {"a": 1}):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
