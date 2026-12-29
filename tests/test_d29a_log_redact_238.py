import json
import math
import unittest

from repo_ready.d29a_log_redact_238 import (
    API_KEY,
    BASIC_AUTH,
    BEARER_TOKEN,
    CREDENTIAL_ASSIGNMENT,
    EMAIL,
    MAX_DEPTH,
    MAX_INT_BITS,
    SENSITIVE_KEY,
    URL_CREDENTIAL,
    LogRedactError,
    RedactedRecord,
    RedactedText,
    RedactionHit,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-looking literals are assembled at run time on purpose.
AWS_KEY = "AKIA" + "A" * 16
GH_PAT = "ghp_" + "a1" * 18
SK_KEY = "sk-" + "Zz9" * 6
SLACK = "xoxb-" + "1" * 12
BEARER = "Bearer " + "eyJhbGciOiJIUzI1NiJ9" + ".payload_part-2"


class TestRedactTextHappy(unittest.TestCase):
    def test_bearer_token_redacted(self) -> None:
        result = redact_text("auth: " + BEARER)
        self.assertEqual(result.text, "auth: Bearer [REDACTED:bearer_token]")
        self.assertEqual(result.rules, (BEARER_TOKEN,))

    def test_bearer_case_insensitive(self) -> None:
        result = redact_text("bearer abc.def-ghi")
        self.assertEqual(result.text, "Bearer [REDACTED:bearer_token]")

    def test_basic_auth_redacted(self) -> None:
        result = redact_text("Basic dXNlcjpwYXNzd29yZA==")
        self.assertEqual(result.text, "Basic [REDACTED:basic_auth]")
        self.assertEqual(result.rules, (BASIC_AUTH,))

    def test_aws_key_redacted(self) -> None:
        result = redact_text("key=" + AWS_KEY + " end")
        self.assertNotIn(AWS_KEY, result.text)
        self.assertIn("[REDACTED:api_key]", result.text)
        self.assertEqual(result.rules, (API_KEY,))

    def test_github_pat_redacted(self) -> None:
        self.assertEqual(redact_text(GH_PAT).text, "[REDACTED:api_key]")

    def test_sk_key_redacted(self) -> None:
        self.assertEqual(redact_text("x " + SK_KEY).text, "x [REDACTED:api_key]")

    def test_slack_token_redacted(self) -> None:
        self.assertEqual(redact_text(SLACK).text, "[REDACTED:api_key]")

    def test_credential_assignment_equals(self) -> None:
        result = redact_text("password=hunter2 user=bob")
        self.assertEqual(result.text, "password=[REDACTED:credential_assignment] user=bob")
        self.assertEqual(result.rules, (CREDENTIAL_ASSIGNMENT,))

    def test_credential_assignment_json_style(self) -> None:
        result = redact_text('{"api_key": "abc123"}')
        self.assertEqual(result.text, '{"api_key": "[REDACTED:credential_assignment]"}')

    def test_credential_assignment_colon_and_quotes(self) -> None:
        result = redact_text("token: 'xyz'; secret=\"q\"")
        self.assertEqual(
            result.text,
            "token: '[REDACTED:credential_assignment]'; secret=\"[REDACTED:credential_assignment]\"",
        )

    def test_url_credential_redacted(self) -> None:
        result = redact_text("https://bob:s3cret@example.com/path")
        self.assertEqual(
            result.text, "https://bob:[REDACTED:url_credential]@example.com/path"
        )
        self.assertEqual(result.rules, (URL_CREDENTIAL,))

    def test_email_redacted(self) -> None:
        result = redact_text("contact alice.b+x@mail.example.org now")
        self.assertEqual(result.text, "contact [REDACTED:email] now")
        self.assertEqual(result.rules, (EMAIL,))

    def test_multiple_rules_sorted_unique(self) -> None:
        result = redact_text("a@b.io " + SLACK + " a@b.io")
        self.assertEqual(result.rules, (API_KEY, EMAIL))
        self.assertEqual(result.text.count("[REDACTED:email]"), 2)

    def test_already_redacted_not_counted(self) -> None:
        result = redact_text("password=[REDACTED:credential_assignment]")
        self.assertEqual(result.rules, ())
        self.assertEqual(result.text, "password=[REDACTED:credential_assignment]")

    def test_returns_redacted_text_type(self) -> None:
        self.assertIsInstance(redact_text("plain"), RedactedText)


class TestRedactTextEdges(unittest.TestCase):
    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), RedactedText("", ()))

    def test_plain_text_untouched(self) -> None:
        self.assertEqual(redact_text("nothing to see").text, "nothing to see")

    def test_tokenizer_word_not_redacted(self) -> None:
        self.assertEqual(redact_text("tokenizer=fast").rules, ())

    def test_short_bearer_not_redacted(self) -> None:
        # "Bearer" followed by a word is not a token pattern at all.
        self.assertEqual(redact_text("Bearer").rules, ())

    def test_aws_key_too_short_not_redacted(self) -> None:
        self.assertEqual(redact_text("AKIA" + "A" * 15).rules, ())

    def test_aws_key_inside_longer_word_not_redacted(self) -> None:
        self.assertEqual(redact_text("X" + AWS_KEY).rules, ())

    def test_unicode_text_preserved(self) -> None:
        self.assertEqual(redact_text("héllo ✓").text, "héllo ✓")

    def test_text_redaction_is_deterministic(self) -> None:
        sample = f"{BEARER} a@b.io password=pw {SLACK}"
        self.assertEqual(redact_text(sample), redact_text(sample))

    def test_rejects_bytes(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(b"password=x")  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(None)  # type: ignore[arg-type]

    def test_rejects_int(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(3)  # type: ignore[arg-type]


class TestRedactRecordHappy(unittest.TestCase):
    def test_nested_strings_redacted_with_paths(self) -> None:
        record = {
            "msg": "login for a@b.io",
            "ctx": {"hdr": "Bearer " + "x" * 24},
            "list": ["ok", SLACK],
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactedRecord)
        self.assertEqual(result.record["msg"], "login for [REDACTED:email]")
        self.assertEqual(result.record["ctx"]["hdr"], "Bearer [REDACTED:bearer_token]")
        self.assertEqual(result.record["list"], ["ok", "[REDACTED:api_key]"])
        self.assertEqual(
            result.hits,
            (
                RedactionHit("$.ctx.hdr", BEARER_TOKEN),
                RedactionHit("$.list[1]", API_KEY),
                RedactionHit("$.msg", EMAIL),
            ),
        )

    def test_sensitive_keys_replaced_regardless_of_value(self) -> None:
        result = redact_record({"password": "plain", "Api-Key": "k", "authorization": "x"})
        self.assertEqual(
            result.record,
            {
                "password": "[REDACTED:sensitive_key]",
                "Api-Key": "[REDACTED:sensitive_key]",
                "authorization": "[REDACTED:sensitive_key]",
            },
        )
        self.assertEqual(
            [h.path for h in result.hits], ["$.Api-Key", "$.authorization", "$.password"]
        )
        self.assertTrue(all(h.rule == SENSITIVE_KEY for h in result.hits))

    def test_sensitive_key_with_container_value_replaced(self) -> None:
        result = redact_record({"tokens": {"a": 1}, "token": ["x", "y"]})
        self.assertEqual(result.record["token"], "[REDACTED:sensitive_key]")
        self.assertEqual(result.record["tokens"], {"a": 1})

    def test_sensitive_key_with_none_stays_none(self) -> None:
        result = redact_record({"password": None})
        self.assertEqual(result.record, {"password": None})
        self.assertEqual(result.hits, ())

    def test_non_string_scalars_preserved(self) -> None:
        record = {"n": 5, "f": 1.5, "b": True, "z": None, "big": 10**30}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.hits, ())

    def test_result_is_deep_copy(self) -> None:
        inner = {"a": ["x"]}
        record = {"inner": inner}
        result = redact_record(record)
        inner["a"].append("mutated")
        self.assertEqual(result.record, {"inner": {"a": ["x"]}})

    def test_output_keys_sorted_and_hits_sorted(self) -> None:
        result = redact_record({"z": "a@b.io", "a": "a@b.io"})
        self.assertEqual(list(result.record), ["a", "z"])
        self.assertEqual([h.path for h in result.hits], ["$.a", "$.z"])

    def test_to_json_deterministic(self) -> None:
        first = redact_record({"b": 1, "a": {"y": "q", "x": None}})
        second = redact_record({"a": {"x": None, "y": "q"}, "b": 1})
        self.assertEqual(first.to_json(), second.to_json())
        self.assertEqual(first.to_json(), '{"a":{"x":null,"y":"q"},"b":1}')

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result.record, {})
        self.assertEqual(result.hits, ())
        self.assertEqual(result.to_json(), "{}")

    def test_empty_list_value(self) -> None:
        self.assertEqual(redact_record({"a": []}).record, {"a": []})

    def test_same_object_twice_is_not_a_cycle(self) -> None:
        shared = ["x"]
        result = redact_record({"a": shared, "b": shared})
        self.assertEqual(result.record, {"a": ["x"], "b": ["x"]})

    def test_boundary_depth_allowed(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        self.assertEqual(redact_record(record).record, record)

    def test_boundary_int_bits_allowed(self) -> None:
        value = 1 << (MAX_INT_BITS - 1)
        self.assertEqual(redact_record({"v": value}).record, {"v": value})

    def test_accepts_mapping_subclass(self) -> None:
        class Custom(dict):
            pass

        self.assertEqual(redact_record(Custom(a="x")).record, {"a": "x"})


class TestRedactRecordErrors(unittest.TestCase):
    def test_record_must_be_mapping(self) -> None:
        for bad in (["a"], "a=1", None, 3, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_non_string_key_nested_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"a": {(1, 2): "x"}})  # type: ignore[dict-item]

    def test_unsupported_value_type_rejected(self) -> None:
        for bad in (b"bytes", {"s"}, (1, 2), object()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"a": bad})  # type: ignore[dict-item]

    def test_unsupported_value_in_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"a": [[{"x"}]]})

    def test_nan_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"a": math.nan})

    def test_infinity_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"a": [1.0, math.inf]})

    def test_huge_int_rejected_without_overflow(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"a": 1 << MAX_INT_BITS})

    def test_depth_exceeded_rejected(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 1):
            node["n"] = {}
            node = node["n"]
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_cycle_rejected(self) -> None:
        cyclic: dict = {}
        cyclic["self"] = cyclic
        with self.assertRaises(LogRedactError):
            redact_record(cyclic)

    def test_cyclic_list_rejected(self) -> None:
        items: list = []
        items.append(items)
        with self.assertRaises(LogRedactError):
            redact_record({"a": items})

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path(self) -> None:
        line = json.dumps({"msg": "mail a@b.io", "password": "pw", "n": 1})
        result = redact_json_line(line)
        self.assertEqual(
            result.to_json(),
            '{"msg":"mail [REDACTED:email]","n":1,"password":"[REDACTED:sensitive_key]"}',
        )

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}").record, {})

    def test_surrounding_whitespace_allowed(self) -> None:
        self.assertEqual(redact_json_line('  {"a": "x"}\n').record, {"a": "x"})

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_line(b"{}")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            redact_json_line(None)  # type: ignore[arg-type]

    def test_malformed_json_rejected(self) -> None:
        for bad in ("", "{", "{'a': 1}", "not json"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_object_rejected(self) -> None:
        for bad in ("[1, 2]", '"s"', "3", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_nan_literal_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": NaN}')

    def test_infinity_literal_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": -Infinity}')

    def test_deep_nesting_rejected_as_log_error(self) -> None:
        line = "[" * 100000 + "]" * 100000
        with self.assertRaises(LogRedactError):
            redact_json_line(line)


if __name__ == "__main__":
    unittest.main()
