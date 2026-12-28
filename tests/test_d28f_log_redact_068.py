import json
import math
import unittest
from collections import OrderedDict

from repo_ready.d28f_log_redact_068 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
    redact_text_with_count,
    redact_value,
)

# Credential-shaped literals are assembled at run time so no full token sits in the source.
BEARER = "Bearer " + "abcDEF123._-~+/=xyz"
SK_KEY = "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0"
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
GH_TOKEN = "gh" + "p_" + "a1B2" * 9
SLACK_TOKEN = "xox" + "b-" + "1234-5678-" + "abcdEFGH" * 2
PEM_HEADER = "-----BEGIN RSA " + "PRIVATE KEY-----"
PEM_FOOTER = "-----END RSA " + "PRIVATE KEY-----"
PASSWORD = "hunter2-long"


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_redacted_keeping_scheme(self) -> None:
        self.assertEqual(redact_text(f"auth: {BEARER}"), f"auth: Bearer {REDACTED}")

    def test_bearer_match_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abcdefgh12345"), f"bearer {REDACTED}")

    def test_short_bearer_value_is_not_treated_as_token(self) -> None:
        self.assertEqual(redact_text("Bearer abc"), "Bearer abc")

    def test_token_shapes_are_redacted(self) -> None:
        for token in (SK_KEY, AWS_KEY, GH_TOKEN, SLACK_TOKEN):
            with self.subTest(token=token[:6]):
                self.assertEqual(redact_text(f"x {token} y"), f"x {REDACTED} y")

    def test_short_sk_prefix_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("sk-short"), "sk-short")

    def test_pem_private_key_block_is_redacted(self) -> None:
        text = f"before {PEM_HEADER}\nMIIBOgIB\n{PEM_FOOTER} after"
        self.assertEqual(redact_text(text), f"before {REDACTED} after")

    def test_url_credentials_keep_user_and_scheme(self) -> None:
        self.assertEqual(
            redact_text("connect https://svc:" + PASSWORD + "@host.example/db"),
            f"connect https://svc:{REDACTED}@host.example/db",
        )

    def test_url_without_password_is_unchanged(self) -> None:
        self.assertEqual(redact_text("see https://host.example/path"), "see https://host.example/path")

    def test_secret_named_assignments_keep_key(self) -> None:
        cases = {
            f"DB_PASSWORD={PASSWORD}": f"DB_PASSWORD={REDACTED}",
            f"api_key: {PASSWORD}": f"api_key: {REDACTED}",
            f'clientSecret="{PASSWORD}"': f'clientSecret="{REDACTED}"',
            f"token='{PASSWORD}'": f"token='{REDACTED}'",
            f"access-token={PASSWORD};": f"access-token={REDACTED};",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), expected)

    def test_non_secret_assignment_is_unchanged(self) -> None:
        self.assertEqual(redact_text("user=alice level=info"), "user=alice level=info")

    def test_already_redacted_assignment_is_stable(self) -> None:
        text = f"password={REDACTED}"
        self.assertEqual(redact_text(text), text)

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail alice.b+x@mail.example.org now"), f"mail {REDACTED} now")

    def test_empty_string_is_returned_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_redaction_is_idempotent(self) -> None:
        text = f"{BEARER} {SK_KEY} alice@example.com password={PASSWORD}"
        once = redact_text(text)
        self.assertEqual(redact_text(once), once)

    def test_redaction_is_deterministic(self) -> None:
        text = f"{GH_TOKEN} bob@example.com"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_with_count_reports_replacements(self) -> None:
        result = redact_text_with_count(f"{SK_KEY} and carol@example.com")
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result, RedactionResult(text=f"{REDACTED} and {REDACTED}", replacements=2))

    def test_with_count_zero_for_clean_text(self) -> None:
        self.assertEqual(redact_text_with_count("hello").replacements, 0)

    def test_redact_text_rejects_non_str(self) -> None:
        for bad in (None, b"bytes", 5, ["a"]):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_text(bad)  # type: ignore[arg-type]

    def test_with_count_rejects_non_str(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text_with_count(3)  # type: ignore[arg-type]


class TestRedactValue(unittest.TestCase):
    def test_nested_strings_are_redacted(self) -> None:
        value = {"msg": f"user alice@example.com sent {SK_KEY}", "meta": {"list": [BEARER]}}
        self.assertEqual(
            redact_value(value),
            {"msg": f"user {REDACTED} sent {REDACTED}", "meta": {"list": [f"Bearer {REDACTED}"]}},
        )

    def test_secret_keys_replace_scalar_values(self) -> None:
        value = {"password": "x", "Authorization": "anything", "api_key": 12345, "ok": "y"}
        self.assertEqual(
            redact_value(value),
            {"password": REDACTED, "Authorization": REDACTED, "api_key": REDACTED, "ok": "y"},
        )

    def test_secret_key_with_container_value_is_recursed(self) -> None:
        self.assertEqual(redact_value({"tokens": [SK_KEY]}), {"tokens": [REDACTED]})

    def test_secret_key_with_null_value_is_redacted(self) -> None:
        self.assertEqual(redact_value({"secret": None}), {"secret": REDACTED})

    def test_non_secret_scalars_pass_through(self) -> None:
        value = {"n": 0, "f": 1.5, "b": False, "z": None, "big": 10**30, "s": ""}
        self.assertEqual(redact_value(value), value)

    def test_bool_is_not_treated_as_int(self) -> None:
        self.assertIs(redact_value(True), True)

    def test_tuple_becomes_list(self) -> None:
        self.assertEqual(redact_value(("a", 1)), ["a", 1])

    def test_empty_containers(self) -> None:
        self.assertEqual(redact_value({}), {})
        self.assertEqual(redact_value([]), [])

    def test_input_is_not_mutated(self) -> None:
        value = {"password": PASSWORD, "list": [SK_KEY]}
        redact_value(value)
        self.assertEqual(value, {"password": PASSWORD, "list": [SK_KEY]})

    def test_non_str_key_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_value({1: "a"})

    def test_unsupported_types_are_rejected(self) -> None:
        for bad in ({1, 2}, frozenset(), b"raw", object(), 1 + 2j):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(LogRedactError):
                    redact_value({"x": bad})

    def test_list_containing_list_is_handled_without_hashing(self) -> None:
        self.assertEqual(redact_value([[1], [2]]), [[1], [2]])

    def test_non_finite_floats_are_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_value([bad])

    def test_huge_int_is_accepted_without_overflow(self) -> None:
        big = 10**400
        self.assertEqual(redact_value(big), big)

    def test_depth_limit_is_inclusive(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH):
            value = [value]
        self.assertEqual(redact_value(value), value)

    def test_depth_beyond_limit_is_rejected(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH + 1):
            value = [value]
        with self.assertRaises(LogRedactError):
            redact_value(value)

    def test_cycle_is_rejected_by_depth_limit(self) -> None:
        cyclic: list[object] = []
        cyclic.append(cyclic)
        with self.assertRaises(LogRedactError):
            redact_value(cyclic)


class TestRedactRecord(unittest.TestCase):
    def test_record_keeps_key_order(self) -> None:
        record = OrderedDict([("zeta", "1"), ("alpha", f"token={PASSWORD}")])
        self.assertEqual(list(redact_record(record)), ["zeta", "alpha"])

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), {})

    def test_record_redacts_values(self) -> None:
        record = {"level": "info", "msg": f"auth {BEARER}", "password": PASSWORD}
        self.assertEqual(
            redact_record(record),
            {"level": "info", "msg": f"auth Bearer {REDACTED}", "password": REDACTED},
        )

    def test_non_mapping_record_is_rejected(self) -> None:
        for bad in (None, [], "text", 3, [("a", 1)]):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_record_with_non_str_key_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({("a",): 1})  # type: ignore[dict-item]

    def test_record_with_non_finite_float_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"latency": math.inf})


class TestRedactJsonLine(unittest.TestCase):
    def test_line_is_redacted_and_sorted(self) -> None:
        line = json.dumps({"msg": f"mail a@example.com", "level": "info", "api_key": SK_KEY})
        out = redact_json_line(line)
        self.assertEqual(out, json.dumps({"api_key": REDACTED, "level": "info", "msg": f"mail {REDACTED}"}, sort_keys=True, separators=(",", ":")))

    def test_same_record_gives_identical_output(self) -> None:
        a = redact_json_line('{"b": 1, "a": 2}')
        b = redact_json_line('{"a":2,"b":1}')
        self.assertEqual(a, b)
        self.assertEqual(a, '{"a":2,"b":1}')

    def test_trailing_newline_and_whitespace_are_accepted(self) -> None:
        self.assertEqual(redact_json_line('  {"a": "x"}\n'), '{"a":"x"}')

    def test_unicode_is_kept_unescaped(self) -> None:
        self.assertEqual(redact_json_line('{"m": "héllo"}'), '{"m":"héllo"}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_malformed_json_is_rejected(self) -> None:
        for bad in ("", "   ", "{", '{"a": }', "not json"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_non_object_json_is_rejected(self) -> None:
        for bad in ("[1, 2]", '"text"', "3", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_nan_constants_are_rejected(self) -> None:
        for bad in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_oversized_integer_literal_is_rejected_cleanly(self) -> None:
        line = '{"n": ' + "9" * 5000 + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_non_str_line_is_rejected(self) -> None:
        for bad in (None, b'{"a": 1}', 1, {"a": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)  # type: ignore[arg-type]

    def test_deep_nesting_line_is_rejected_cleanly(self) -> None:
        line = '{"a": ' + "[" * (MAX_DEPTH + 5) + "]" * (MAX_DEPTH + 5) + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)


class TestErrorType(unittest.TestCase):
    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


if __name__ == "__main__":
    unittest.main()
