import copy
import dataclasses
import json
import unittest

from repo_ready.d28f_log_redact_138 import (
    DEFAULT_PLACEHOLDER,
    Redaction,
    RedactionConfig,
    RedactionError,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
# Credential-shaped values are assembled from parts so no literal secret exists here.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
OPENAI_KEY = "sk" + "-" + "x9" * 12
BEARER_VALUE = "abc" + ".def-ghi_" + "123=="


class TestRedactText(unittest.TestCase):
    def test_bearer_token_keeps_scheme(self) -> None:
        text, counts = redact_text(f"Authorization: Bearer {BEARER_VALUE} ok")
        self.assertEqual(text, f"Authorization: Bearer {R} ok")
        self.assertEqual(counts, {"bearer": 1})

    def test_bearer_is_case_insensitive(self) -> None:
        text, _ = redact_text(f"bearer  {BEARER_VALUE}")
        self.assertEqual(text, f"bearer  {R}")

    def test_api_key_formats(self) -> None:
        text, counts = redact_text(f"{AWS_KEY} {GITHUB_TOKEN} {OPENAI_KEY}")
        self.assertEqual(text, f"{R} {R} {R}")
        self.assertEqual(counts, {"api_key": 3})

    def test_short_lookalikes_are_kept(self) -> None:
        text = "AKIA123 sk-short ghp_abc"
        self.assertEqual(redact_text(text), (text, {}))

    def test_credential_assignments_keep_key(self) -> None:
        text, counts = redact_text("password=hunter2&user=bob api-key: s3cr3t, Token = abc")
        self.assertEqual(text, f"password={R}&user=bob api-key: {R}, Token = {R}")
        self.assertEqual(counts, {"credential": 3})

    def test_email_addresses(self) -> None:
        text, counts = redact_text("from alice.smith+logs@mail.example.co.uk to bob@example.com")
        self.assertEqual(text, f"from {R} to {R}")
        self.assertEqual(counts, {"email": 2})

    def test_not_an_email(self) -> None:
        for text in ("user@localhost", "@example.com", "a@b"):
            self.assertEqual(redact_text(text), (text, {}))

    def test_counts_follow_kind_order(self) -> None:
        _, counts = redact_text(f"x@example.com Bearer {BEARER_VALUE} {AWS_KEY} pwd=1")
        self.assertEqual(list(counts), ["bearer", "api_key", "credential", "email"])

    def test_placeholder_is_not_redacted_again(self) -> None:
        once, _ = redact_text(f"token={R}")
        self.assertEqual(once, f"token={R}")
        twice, _ = redact_text("password=x", placeholder="password=y")
        self.assertEqual(twice, "password=password=y")

    def test_empty_and_clean_text(self) -> None:
        self.assertEqual(redact_text(""), ("", {}))
        self.assertEqual(redact_text("all good"), ("all good", {}))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(RedactionError):
            redact_text(None)  # type: ignore[arg-type]
        with self.assertRaises(RedactionError):
            redact_text("x", placeholder="")


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": f"login by bob@example.com with Bearer {BEARER_VALUE}",
            "level": "info",
            "user": {"password": "hunter2", "id": 7},
            "headers": [{"Authorization": "Basic Zm9v"}, {"X-Trace": "abc"}],
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "headers": [{"Authorization": R}, {"X-Trace": "abc"}],
                "level": "info",
                "msg": f"login by {R} with Bearer {R}",
                "user": {"id": 7, "password": R},
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("/headers/0/Authorization", "key", 1),
                Redaction("/msg", "bearer", 1),
                Redaction("/msg", "email", 1),
                Redaction("/user/password", "key", 1),
            ),
        )
        self.assertEqual(result.total, 4)

    def test_sensitive_key_replaces_any_value_type(self) -> None:
        record = {"api_key": {"nested": [1, 2]}, "Client-Secret": 42, "token": None}
        result = redact_record(record)
        self.assertEqual(result.record, {"Client-Secret": R, "api_key": R, "token": R})
        self.assertEqual([r.kind for r in result.redactions], ["key"] * 3)

    def test_output_keys_sorted_and_deterministic(self) -> None:
        record = {"b": "x@example.com", "a": {"z": 1, "y": f"pwd={AWS_KEY}"}}
        first = redact_record(record)
        self.assertEqual(list(first.record), ["a", "b"])
        self.assertEqual(list(first.record["a"]), ["y", "z"])
        reordered = {"a": {"y": f"pwd={AWS_KEY}", "z": 1}, "b": "x@example.com"}
        self.assertEqual(first, redact_record(reordered))

    def test_input_not_mutated(self) -> None:
        record = {"password": "hunter2", "items": ["x@example.com"]}
        snapshot = copy.deepcopy(record)
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))
        self.assertEqual(redact_record({"a": [], "b": {}, "c": ""}).redactions, ())

    def test_scalars_pass_through(self) -> None:
        record = {"n": None, "t": True, "i": -1, "f": 1.5}
        self.assertEqual(redact_record(record).record, record)

    def test_pointer_escaping(self) -> None:
        result = redact_record({"a/b": {"c~d": "x@example.com"}})
        self.assertEqual(result.redactions, (Redaction("/a~1b/c~0d", "email", 1),))

    def test_multiple_matches_counted(self) -> None:
        result = redact_record({"m": "a@example.com, b@example.com"})
        self.assertEqual(result.redactions, (Redaction("/m", "email", 2),))
        self.assertEqual(result.total, 2)

    def test_custom_config(self) -> None:
        config = RedactionConfig(placeholder="***", sensitive_keys=frozenset({"SSN"}))
        result = redact_record({"ssn": "123", "password": "hunter2"}, config)
        self.assertEqual(result.record, {"password": "hunter2", "ssn": "***"})
        self.assertEqual(config.sensitive_keys, frozenset({"ssn"}))

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": {}}}, config).record, {"a": {"b": {}}})
        with self.assertRaises(RedactionError) as ctx:
            redact_record({"a": {"b": {"c": []}}}, config)
        self.assertEqual(str(ctx.exception), "/a/b/c: nesting exceeds max_depth 3")
        self.assertEqual(redact_record({}, RedactionConfig(max_depth=1)).record, {})

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.redactions = ()  # type: ignore[misc]


class TestRecordErrors(unittest.TestCase):
    def assert_error(self, record: object, message: str) -> None:
        with self.assertRaises(RedactionError) as ctx:
            redact_record(record)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_mapping_record(self) -> None:
        for record in (None, [], "x", 3):
            self.assert_error(record, "record must be a JSON object")

    def test_non_string_keys(self) -> None:
        self.assert_error({"a": {1: "x"}}, "/a: object keys must be strings")
        self.assert_error({1: "x"}, "record: object keys must be strings")

    def test_unsupported_types(self) -> None:
        self.assert_error({"a": ("x",)}, "/a: unsupported type tuple")
        self.assert_error({"a": [b"x"]}, "/a/0: unsupported type bytes")

    def test_non_finite_floats(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            self.assert_error({"x": value}, "/x: non-finite float is not valid JSON")

    def test_error_does_not_leak_values(self) -> None:
        with self.assertRaises(RedactionError) as ctx:
            redact_record({"k": ("hunter2",)})
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_config_argument(self) -> None:
        with self.assertRaises(RedactionError):
            redact_record({}, {"placeholder": "x"})  # type: ignore[arg-type]


class TestConfigValidation(unittest.TestCase):
    def test_invalid_values(self) -> None:
        cases = [
            {"placeholder": ""},
            {"placeholder": 1},
            {"sensitive_keys": {"a"}},
            {"sensitive_keys": frozenset({""})},
            {"sensitive_keys": frozenset({"-_"})},
            {"sensitive_keys": frozenset({1})},
            {"max_depth": 0},
            {"max_depth": True},
            {"max_depth": 2.0},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(RedactionError):
                RedactionConfig(**kwargs)  # type: ignore[arg-type]

    def test_empty_sensitive_keys_allowed(self) -> None:
        config = RedactionConfig(sensitive_keys=frozenset())
        self.assertEqual(redact_record({"password": "x"}, config).record, {"password": "x"})


class TestRedactJsonLine(unittest.TestCase):
    def test_round_trip(self) -> None:
        line = json.dumps({"z": "é", "msg": f"key {AWS_KEY}", "password": "hunter2"})
        self.assertEqual(
            redact_json_line(line),
            f'{{"msg":"key {R}","password":"{R}","z":"é"}}',
        )

    def test_deterministic_output(self) -> None:
        a = redact_json_line('{"b": 1, "a": "x@example.com"}')
        b = redact_json_line('{"a": "x@example.com", "b": 1}')
        self.assertEqual(a, b)

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_invalid_lines(self) -> None:
        cases = {
            "": "line is empty",
            "   ": "line is empty",
            "{bad": "line is not valid JSON (column 2)",
            "[1, 2]": "record must be a JSON object",
            '"text"': "record must be a JSON object",
            '{"a": 1, "a": 2}': "line contains a duplicate object key",
            '{"a": NaN}': "line contains non-finite number NaN",
            '{"a": -Infinity}': "line contains non-finite number -Infinity",
        }
        for line, message in cases.items():
            with self.subTest(line=line), self.assertRaises(RedactionError) as ctx:
                redact_json_line(line)
            self.assertEqual(str(ctx.exception), message)

    def test_non_string_line(self) -> None:
        with self.assertRaises(RedactionError):
            redact_json_line(b"{}")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
