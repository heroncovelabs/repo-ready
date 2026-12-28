import json
import math
import unittest

from repo_ready.d28f_log_redact_058 import (
    CATEGORIES,
    MAX_DEPTH,
    PLACEHOLDER,
    LogRedactError,
    RedactedRecord,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped literals are assembled at run time so no source line holds a real-looking token.
SK_TOKEN = "sk-" + "A1b2C3d4" * 2
GHP_TOKEN = "ghp_" + "x" * 20
XOXB_TOKEN = "xoxb-" + "1" * 12
AKIA_TOKEN = "AKIA" + "ABCDEFGHIJKLMNOP"


class TestRedactTextHappy(unittest.TestCase):
    def test_bearer_token_is_masked(self) -> None:
        result = redact_text("Authorization: Bearer abc.def-ghi_jkl~mno+pq/rs==")
        self.assertEqual(result.text, f"Authorization: Bearer {PLACEHOLDER}")
        self.assertEqual(result.counts, (("bearer_token", 1),))

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abc123").text, f"bearer {PLACEHOLDER}")

    def test_credential_assignment_equals(self) -> None:
        result = redact_text("password=hunter2 next")
        self.assertEqual(result.text, f"password={PLACEHOLDER} next")
        self.assertEqual(result.counts, (("credential", 1),))

    def test_credential_assignment_colon_and_quoted_json(self) -> None:
        result = redact_text('{"api_key": "abcdef"}')
        self.assertEqual(result.text, f'{{"api_key": {PLACEHOLDER}}}')
        self.assertEqual(result.counts, (("credential", 1),))

    def test_api_key_header_style(self) -> None:
        self.assertEqual(redact_text("x-api-key: k123").text, f"x-api-key: {PLACEHOLDER}")

    def test_access_key_and_client_secret(self) -> None:
        result = redact_text("access_key=AAA client-secret: BBB")
        self.assertEqual(result.text, f"access_key={PLACEHOLDER} client-secret: {PLACEHOLDER}")
        self.assertEqual(result.counts, (("credential", 2),))

    def test_prefixed_tokens(self) -> None:
        for token in (SK_TOKEN, GHP_TOKEN, XOXB_TOKEN, AKIA_TOKEN):
            with self.subTest(token=token[:4]):
                result = redact_text(f"value {token} end")
                self.assertEqual(result.text, f"value {PLACEHOLDER} end")
                self.assertEqual(result.counts, (("prefixed_token", 1),))

    def test_email_address(self) -> None:
        result = redact_text("user jane.doe+ops@example.co.uk logged in")
        self.assertEqual(result.text, f"user {PLACEHOLDER} logged in")
        self.assertEqual(result.counts, (("email", 1),))

    def test_multiple_categories_counted_in_fixed_order(self) -> None:
        text = f"a@b.io Bearer tok1 token=zz {SK_TOKEN}"
        result = redact_text(text)
        self.assertEqual(
            result.counts,
            (("bearer_token", 1), ("credential", 1), ("email", 1), ("prefixed_token", 1)),
        )
        self.assertEqual(result.total, 4)

    def test_result_is_frozen_dataclass(self) -> None:
        result = redact_text("plain")
        self.assertIsInstance(result, RedactionResult)
        with self.assertRaises(AttributeError):
            result.text = "x"  # type: ignore[misc]


class TestRedactTextEdgeCases(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), RedactionResult("", ()))

    def test_clean_text_has_no_counts(self) -> None:
        result = redact_text("nothing sensitive here: 42")
        self.assertEqual(result.text, "nothing sensitive here: 42")
        self.assertEqual(result.counts, ())
        self.assertEqual(result.total, 0)

    def test_placeholder_text_not_matched_again(self) -> None:
        once = redact_text("password=abc Bearer xyz")
        twice = redact_text(once.text)
        self.assertEqual(twice.text, once.text)
        self.assertEqual(twice.counts, ())

    def test_idempotent_on_mixed_input(self) -> None:
        text = f"mail a@b.com {SK_TOKEN} token: t0k3n Bearer q.w"
        once = redact_text(text)
        self.assertEqual(redact_text(once.text), RedactionResult(once.text, ()))

    def test_short_prefix_not_treated_as_token(self) -> None:
        self.assertEqual(redact_text("sk-short").counts, ())

    def test_bearer_word_without_token_is_kept(self) -> None:
        self.assertEqual(redact_text("Bearer").counts, ())

    def test_non_ascii_text_is_preserved(self) -> None:
        result = redact_text("héllo wörld 日本 password=x")
        self.assertEqual(result.text, f"héllo wörld 日本 password={PLACEHOLDER}")

    def test_wrong_type_raises_type_error(self) -> None:
        for bad in (None, b"bytes", 1, ["x"], {"a": 1}):
            with self.subTest(value=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_sensitive_keys_are_replaced_wholesale(self) -> None:
        result = redact_record({"password": "p", "Authorization": "Bearer x", "msg": "ok"})
        self.assertIsInstance(result, RedactedRecord)
        self.assertEqual(
            result.data,
            {"password": PLACEHOLDER, "Authorization": PLACEHOLDER, "msg": "ok"},
        )
        self.assertEqual(result.counts, (("sensitive_key", 2),))

    def test_sensitive_key_normalisation_dash_and_case(self) -> None:
        result = redact_record({"API-Key": "k", "Set-Cookie": "c", "private_key": "pk"})
        self.assertEqual(
            result.data,
            {"API-Key": PLACEHOLDER, "Set-Cookie": PLACEHOLDER, "private_key": PLACEHOLDER},
        )

    def test_sensitive_key_with_none_value_stays_none(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.data, {"token": None})
        self.assertEqual(result.counts, ())

    def test_sensitive_key_with_nested_value_is_replaced(self) -> None:
        result = redact_record({"secret": {"inner": 1}})
        self.assertEqual(result.data, {"secret": PLACEHOLDER})

    def test_nested_dicts_and_lists_are_redacted(self) -> None:
        record = {
            "event": {"users": ["a@b.com", {"msg": "Bearer tkn"}]},
            "count": 3,
        }
        result = redact_record(record)
        self.assertEqual(
            result.data,
            {
                "event": {"users": [PLACEHOLDER, {"msg": f"Bearer {PLACEHOLDER}"}]},
                "count": 3,
            },
        )
        self.assertEqual(result.counts, (("bearer_token", 1), ("email", 1)))

    def test_tuple_values_become_lists(self) -> None:
        self.assertEqual(redact_record({"t": ("a", 1)}).data, {"t": ["a", 1]})

    def test_scalars_pass_through(self) -> None:
        record = {"n": None, "b": True, "i": 10**30, "f": 1.5, "s": ""}
        self.assertEqual(redact_record(record).data, record)

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "p", "nested": {"msg": "a@b.com"}}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactedRecord({}, ()))

    def test_key_order_is_preserved(self) -> None:
        result = redact_record({"z": "1", "a": "2", "m": "3"})
        self.assertEqual(list(result.data), ["z", "a", "m"])

    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in (None, [], "text", 3, ("a", 1)):
            with self.subTest(value=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_unsupported_value_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"x": object()})
        with self.assertRaises(TypeError):
            redact_record({"x": {1, 2}})
        with self.assertRaises(TypeError):
            redact_record({"x": b"raw"})

    def test_non_str_key_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({1: "a"})  # type: ignore[dict-item]
        with self.assertRaises(LogRedactError):
            redact_record({None: "a"})  # type: ignore[dict-item]

    def test_non_finite_float_raises(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(value=bad):
                with self.assertRaises(LogRedactError):
                    redact_record({"x": bad})

    def test_depth_limit_boundary(self) -> None:
        def nested(levels: int) -> dict:
            node: dict = {"leaf": "v"}
            for _ in range(levels):
                node = {"n": node}
            return node

        # Depth of the root mapping is 1, so MAX_DEPTH-1 wrappers stay within the limit.
        self.assertEqual(redact_record(nested(MAX_DEPTH - 2)).counts, ())
        with self.assertRaises(LogRedactError):
            redact_record(nested(MAX_DEPTH + 5))

    def test_self_referencing_list_hits_depth_limit(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(LogRedactError):
            redact_record({"x": cyclic})

    def test_categories_constant(self) -> None:
        self.assertEqual(
            CATEGORIES,
            ("bearer_token", "credential", "email", "prefixed_token", "sensitive_key"),
        )


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path_sorted_compact_output(self) -> None:
        line = '{"b": "user a@b.com", "a": {"token": "t"}, "n": 1.5}'
        self.assertEqual(
            redact_json_line(line),
            f'{{"a":{{"token":"{PLACEHOLDER}"}},"b":"user {PLACEHOLDER}","n":1.5}}',
        )

    def test_output_is_deterministic(self) -> None:
        a = redact_json_line('{"z":1,"a":"Bearer q"}')
        b = redact_json_line('{"a":"Bearer q","z":1}')
        self.assertEqual(a, b)

    def test_idempotent(self) -> None:
        once = redact_json_line('{"msg":"password=abc a@b.io"}')
        self.assertEqual(redact_json_line(once), once)

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_unicode_escape_round_trip(self) -> None:
        out = redact_json_line('{"msg":"caf\\u00e9 password=x"}')
        self.assertEqual(json.loads(out), {"msg": f"caf\u00e9 password={PLACEHOLDER}"})

    def test_wrong_argument_type_raises_type_error(self) -> None:
        for bad in (None, b"{}", {"a": 1}):
            with self.subTest(value=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)  # type: ignore[arg-type]

    def test_malformed_json_raises(self) -> None:
        for bad in ("", "{", "not json", '{"a": }'):
            with self.subTest(line=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_non_object_json_raises(self) -> None:
        for bad in ("[]", '"text"', "42", "null", "true"):
            with self.subTest(line=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_nan_literal_raises(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"x": NaN}')

    def test_huge_integer_literal_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"x": ' + "9" * 5000 + "}")

    def test_deep_nesting_raises_log_redact_error(self) -> None:
        line = '{"x":' + "[" * 5000 + "]" * 5000 + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_depth_over_limit_raises(self) -> None:
        line = '{"x":' + "[" * (MAX_DEPTH + 2) + "]" * (MAX_DEPTH + 2) + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)


if __name__ == "__main__":
    unittest.main()
