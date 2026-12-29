import json
import math
import unittest

from repo_ready.d29a_log_redact_198 import (
    MAX_DEPTH,
    REDACTED,
    RecordRedaction,
    TextRedaction,
    redact_json_line,
    redact_record,
    redact_text,
)

# Token-shaped fixtures are assembled at run time so no literal credential appears in source.
AWS_KEY = "AKIA" + "0" * 16
GH_TOKEN = "ghp_" + "a" * 36
SLACK_TOKEN = "xoxb-" + "1" * 12
SK_TOKEN = "sk-" + "b" * 20


class TestRedactTextHappy(unittest.TestCase):
    def test_returns_text_result_type(self) -> None:
        result = redact_text("nothing here")
        self.assertIsInstance(result, TextRedaction)
        self.assertEqual(result.text, "nothing here")
        self.assertEqual(result.counts, ())

    def test_bearer_token_redacted_keeping_scheme(self) -> None:
        result = redact_text("auth: Bearer abcdef123456.xyz")
        self.assertEqual(result.text, f"auth: Bearer {REDACTED}")
        self.assertEqual(result.counts, (("bearer_token", 1),))

    def test_bearer_scheme_case_insensitive(self) -> None:
        result = redact_text("bearer abcdef123456")
        self.assertEqual(result.text, f"Bearer {REDACTED}".replace("Bearer", "bearer"))

    def test_bearer_short_token_not_matched(self) -> None:
        self.assertEqual(redact_text("Bearer abc").text, "Bearer abc")

    def test_aws_access_key_redacted(self) -> None:
        result = redact_text(f"key={AWS_KEY} end")
        self.assertNotIn(AWS_KEY, result.text)
        self.assertIn("api_key", dict(result.counts))

    def test_github_token_redacted(self) -> None:
        self.assertEqual(redact_text(f"t {GH_TOKEN}").text, f"t {REDACTED}")

    def test_slack_token_redacted(self) -> None:
        self.assertEqual(redact_text(f"t {SLACK_TOKEN}").text, f"t {REDACTED}")

    def test_sk_token_redacted(self) -> None:
        self.assertEqual(redact_text(f"t {SK_TOKEN}").text, f"t {REDACTED}")

    def test_key_value_password_redacted(self) -> None:
        result = redact_text("login password=hunter2 ok")
        self.assertEqual(result.text, f"login password={REDACTED} ok")
        self.assertEqual(result.counts, (("credential", 1),))

    def test_key_value_quoted_api_key_redacted(self) -> None:
        result = redact_text('cfg api_key: "s3cr3tvalue"')
        self.assertEqual(result.text, f'cfg api_key: "{REDACTED}"')

    def test_url_credentials_redacted(self) -> None:
        result = redact_text("db https://user:pw@example.com/x")
        self.assertEqual(result.text, f"db https://{REDACTED}@example.com/x")

    def test_email_redacted(self) -> None:
        result = redact_text("contact jane.doe@example.org now")
        self.assertEqual(result.text, f"contact {REDACTED} now")
        self.assertEqual(result.counts, (("email", 1),))

    def test_multiple_categories_counted_sorted(self) -> None:
        result = redact_text(f"a@b.io {GH_TOKEN} token=zzzzzz")
        self.assertEqual(
            result.counts,
            (("api_key", 1), ("credential", 1), ("email", 1)),
        )

    def test_idempotent(self) -> None:
        once = redact_text(f"Bearer abcdefgh1 a@b.io password=x {GH_TOKEN}")
        twice = redact_text(once.text)
        self.assertEqual(twice.text, once.text)
        self.assertEqual(twice.counts, ())

    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), TextRedaction(text="", counts=()))


class TestRedactTextErrors(unittest.TestCase):
    def test_non_str_rejected(self) -> None:
        for bad in (None, 1, b"bytes", ["a"], {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)


class TestRedactRecordHappy(unittest.TestCase):
    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertIsInstance(result, RecordRedaction)
        self.assertEqual(result.record, {})
        self.assertEqual(result.counts, ())

    def test_secret_fields_fully_redacted(self) -> None:
        result = redact_record({"api_key": "abc", "Password": 12345, "clientSecret": True})
        self.assertEqual(
            result.record,
            {"Password": REDACTED, "api_key": REDACTED, "clientSecret": REDACTED},
        )
        self.assertEqual(result.counts, (("secret_field", 3),))

    def test_none_secret_field_left_alone(self) -> None:
        self.assertEqual(redact_record({"token": None}).record, {"token": None})

    def test_string_values_scrubbed(self) -> None:
        result = redact_record({"msg": f"hdr Bearer abcdefgh12 for a@b.io {GH_TOKEN}"})
        self.assertEqual(result.record, {"msg": f"hdr Bearer {REDACTED} for {REDACTED} {REDACTED}"})
        self.assertEqual(result.counts, (("api_key", 1), ("bearer_token", 1), ("email", 1)))

    def test_nested_mapping_and_list(self) -> None:
        record = {"outer": {"items": ["a@b.io", {"secret": "x"}, 3]}}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"outer": {"items": [REDACTED, {"secret": REDACTED}, 3]}},
        )

    def test_tuple_becomes_list(self) -> None:
        self.assertEqual(redact_record({"t": (1, "x")}).record, {"t": [1, "x"]})

    def test_scalars_preserved(self) -> None:
        record = {"n": 0, "f": 1.5, "b": False, "z": None, "big": 10**30}
        self.assertEqual(redact_record(record).record, record)

    def test_output_keys_sorted(self) -> None:
        result = redact_record({"b": 1, "a": {"d": 1, "c": 2}})
        self.assertEqual(list(result.record), ["a", "b"])
        self.assertEqual(list(result.record["a"]), ["c", "d"])  # type: ignore[index]

    def test_input_not_modified(self) -> None:
        record = {"password": "x", "n": {"msg": "a@b.io"}}
        redact_record(record)
        self.assertEqual(record, {"password": "x", "n": {"msg": "a@b.io"}})

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        first = redact_record({"x": 1, "y": "a@b.io"})
        second = redact_record({"y": "a@b.io", "x": 1})
        self.assertEqual(first, second)

    def test_depth_at_limit_accepted(self) -> None:
        record: dict[str, object] = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            child: dict[str, object] = {}
            node["k"] = child
            node = child
        self.assertEqual(redact_record(record).counts, ())


class TestRedactRecordErrors(unittest.TestCase):
    def test_non_mapping_rejected(self) -> None:
        for bad in (None, [], "", 0, False, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)

    def test_non_str_top_level_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})

    def test_non_str_nested_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"a": {(1, 2): "x"}})

    def test_non_str_key_rejected_even_when_secret_named(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"password": "x", None: "y"})

    def test_unsupported_value_type_rejected(self) -> None:
        for bad in (set(), {1}, object(), b"raw", ["a", {"b"}]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": bad})

    def test_list_holding_list_accepted(self) -> None:
        self.assertEqual(redact_record({"v": [[1], ["a@b.io"]]}).record, {"v": [[1], [REDACTED]]})

    def test_list_holding_set_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"v": [[1], {2}]})

    def test_secret_field_with_unsupported_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"token": object()})

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_record({"v": math.nan})

    def test_infinity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_record({"v": math.inf})

    def test_secret_field_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_record({"password": math.nan})

    def test_too_deep_rejected(self) -> None:
        record: dict[str, object] = {}
        node = record
        for _ in range(MAX_DEPTH + 5):
            child: dict[str, object] = {}
            node["k"] = child
            node = child
        with self.assertRaises(ValueError):
            redact_record(record)


class TestRedactJsonLineHappy(unittest.TestCase):
    def test_canonical_output(self) -> None:
        line = '{"msg": "login password=hunter2", "b": 1, "a": "x@y.io"}'
        self.assertEqual(
            redact_json_line(line),
            '{"a":"[REDACTED]","b":1,"msg":"login password=[REDACTED]"}',
        )

    def test_output_is_valid_json_round_trip(self) -> None:
        out = redact_json_line('{"token": "t", "n": [1, 2.5, null, true]}')
        self.assertEqual(json.loads(out), {"n": [1, 2.5, None, True], "token": REDACTED})

    def test_surrounding_whitespace_allowed(self) -> None:
        self.assertEqual(redact_json_line('  {"a": 1}\n'), '{"a":1}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_deterministic(self) -> None:
        line = '{"z": "a@b.io", "y": {"secret": 1}}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))


class TestRedactJsonLineErrors(unittest.TestCase):
    def test_non_str_rejected(self) -> None:
        for bad in (None, b"{}", {"a": 1}, 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)

    def test_blank_rejected(self) -> None:
        for bad in ("", "   ", "\n\t"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_malformed_json_rejected(self) -> None:
        for bad in ("{", '{"a": }', "not json", '{"a": 1} trailing'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_non_object_json_rejected(self) -> None:
        for bad in ("[]", '"s"', "1", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_nan_constant_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line('{"v": NaN}')

    def test_infinity_constant_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line('{"v": Infinity}')

    def test_too_deep_nesting_rejected(self) -> None:
        line = '{"a": ' + "[" * 5000 + "]" * 5000 + "}"
        with self.assertRaises(ValueError):
            redact_json_line(line)

    def test_too_deep_schema_rejected(self) -> None:
        line = "{" + '"k": {' * (MAX_DEPTH + 5) + "}" * (MAX_DEPTH + 5) + "}"
        with self.assertRaises(ValueError):
            redact_json_line(line)


if __name__ == "__main__":
    unittest.main()
