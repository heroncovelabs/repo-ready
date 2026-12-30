import copy
import dataclasses
import json
import unittest

from repo_ready.d30a_log_redact_198 import (
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionConfig,
    RedactionResult,
    parse_log_line,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped values are assembled from parts so no full literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234567890-abcdef"
BEARER = "eyJhbGciOi" + "Jub25lIn0.payload.sig"


class TestRedactText(unittest.TestCase):
    def test_empty_and_clean_text_unchanged(self) -> None:
        self.assertEqual(redact_text(""), ("", ()))
        self.assertEqual(redact_text("request served in 12ms"), ("request served in 12ms", ()))

    def test_bearer_token(self) -> None:
        text, rules = redact_text(f"Authorization: Bearer {BEARER}")
        self.assertEqual(text, f"Authorization: Bearer {REDACTED}")
        self.assertEqual(rules, ("bearer_token",))

    def test_bearer_is_case_insensitive_and_keeps_prefix(self) -> None:
        text, _ = redact_text(f"bearer  {BEARER}==")
        self.assertEqual(text, f"bearer  {REDACTED}")

    def test_api_key_shapes(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN):
            with self.subTest(key=key[:4]):
                self.assertEqual(redact_text(f"using {key} now"), (f"using {REDACTED} now", ("api_key",)))

    def test_near_miss_api_key_shapes_untouched(self) -> None:
        for text in ("AKIA" + "ABCD" * 3, "ghp_short", "xoxb-123"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (text, ()))

    def test_credential_assignments(self) -> None:
        cases = {
            "password=hunter2 user=bob": f"password={REDACTED} user=bob",
            "db_password: hunter2": f"db_password: {REDACTED}",
            "api-key=hunter2&page=2": f"api-key={REDACTED}&page=2",
            'secret="hunter 2" ok': f'secret="{REDACTED}" ok',
            "token='abc def'": f"token='{REDACTED}'",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(redact_text(raw), (expected, ("credential",)))

    def test_empty_credential_value_left_alone(self) -> None:
        self.assertEqual(redact_text('password=""'), ('password=""', ()))

    def test_credential_key_needs_boundary(self) -> None:
        self.assertEqual(redact_text("nopwdx=1"), ("nopwdx=1", ()))

    def test_url_credentials(self) -> None:
        text, rules = redact_text("postgres://app:hunter2@db.internal:5432/main")
        self.assertEqual(text, f"postgres://app:{REDACTED}@db.internal:5432/main")
        self.assertEqual(rules, ("url_credentials",))

    def test_email(self) -> None:
        text, rules = redact_text("contact alice.smith+logs@example.co.uk, thanks")
        self.assertEqual(text, f"contact {REDACTED}, thanks")
        self.assertEqual(rules, ("email",))

    def test_not_an_email(self) -> None:
        for text in ("user@localhost", "@example.com", "a@b.c"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (text, ()))

    def test_rules_reported_once_in_fixed_order(self) -> None:
        raw = f"bob@example.com Bearer {BEARER} {AWS_KEY} bob@example.com password=hunter2"
        text, rules = redact_text(raw)
        self.assertEqual(rules, ("bearer_token", "api_key", "credential", "email"))
        self.assertNotIn("hunter2", text)
        self.assertNotIn(AWS_KEY, text)
        self.assertEqual(text.count(REDACTED), 5)

    def test_key_already_redacted_not_double_counted(self) -> None:
        text, rules = redact_text(f"api_key={AWS_KEY}")
        self.assertEqual(text, f"api_key={REDACTED}")
        self.assertEqual(rules, ("api_key",))

    def test_idempotent(self) -> None:
        once, _ = redact_text(f"password=hunter2 Bearer {BEARER} bob@example.com")
        self.assertEqual(redact_text(once), (once, ()))

    def test_custom_placeholder(self) -> None:
        config = RedactionConfig(placeholder="***")
        self.assertEqual(redact_text("password=hunter2", config), ("password=***", ("credential",)))

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "text must be a string"):
            redact_text(b"password=hunter2")  # type: ignore[arg-type]

    def test_rejects_bad_config(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "config must be a RedactionConfig"):
            redact_text("x", {"placeholder": "x"})  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))
        self.assertFalse(redact_record({}).redacted)

    def test_sensitive_keys_replaced_whole(self) -> None:
        record = {
            "password": "hunter2",
            "Authorization": f"Bearer {BEARER}",
            "clientSecret": {"nested": ["x"]},
            "max_tokens": 100,
            "level": "info",
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "Authorization": REDACTED,
                "clientSecret": REDACTED,
                "level": "info",
                "max_tokens": REDACTED,
                "password": REDACTED,
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction(("Authorization",), "sensitive_key"),
                Redaction(("clientSecret",), "sensitive_key"),
                Redaction(("max_tokens",), "sensitive_key"),
                Redaction(("password",), "sensitive_key"),
            ),
        )
        self.assertTrue(result.redacted)

    def test_nested_strings_scanned_with_paths(self) -> None:
        record = {
            "msg": "login by bob@example.com",
            "ctx": {"headers": [f"Bearer {BEARER}", "Accept: */*"], "count": 3, "ratio": 0.5, "ok": True, "none": None},
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "ctx": {"count": 3, "headers": [f"Bearer {REDACTED}", "Accept: */*"], "none": None, "ok": True, "ratio": 0.5},
                "msg": f"login by {REDACTED}",
            },
        )
        self.assertEqual(
            result.redactions,
            (Redaction(("ctx", "headers", 0), "bearer_token"), Redaction(("msg",), "email")),
        )

    def test_output_keys_sorted_and_order_independent(self) -> None:
        a = redact_record({"b": "x@example.com", "a": "password=1", "c": [{"z": 1, "y": 2}]})
        b = redact_record({"c": [{"y": 2, "z": 1}], "a": "password=1", "b": "x@example.com"})
        self.assertEqual(a, b)
        self.assertEqual(list(a.record), ["a", "b", "c"])
        self.assertEqual(list(a.record["c"][0]), ["y", "z"])  # type: ignore[index]
        self.assertEqual(a.to_json(), b.to_json())

    def test_input_not_mutated(self) -> None:
        record = {"password": "hunter2", "msg": ["bob@example.com"]}
        snapshot = copy.deepcopy(record)
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_custom_fragments(self) -> None:
        config = RedactionConfig(sensitive_key_fragments=("ssn",))
        result = redact_record({"user_SSN": "123", "password": "hunter2"}, config)
        self.assertEqual(result.record, {"password": "hunter2", "user_SSN": REDACTED})

    def test_empty_fragments_disable_key_rule(self) -> None:
        config = RedactionConfig(sensitive_key_fragments=())
        self.assertEqual(redact_record({"token": "abc"}, config).redactions, ())

    def test_to_json(self) -> None:
        result = redact_record({"b": "é", "a": [1, 2.5, None]})
        self.assertEqual(result.to_json(), '{"a":[1,2.5,null],"b":"é"}')

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            redact_record({}).redactions = ()  # type: ignore[misc]

    def test_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": [1]}}, config).record, {"a": {"b": [1]}})
        for too_deep in ({"a": {"b": [[]]}}, {"a": [{"b": {}}]}):
            with self.subTest(record=too_deep):
                with self.assertRaisesRegex(LogRedactError, "max_depth 3"):
                    redact_record(too_deep, config)

    def test_depth_one_allows_only_flat_records(self) -> None:
        config = RedactionConfig(max_depth=1)
        self.assertEqual(redact_record({"a": 1}, config).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, config)

    def test_cycle_rejected_by_depth(self) -> None:
        record: dict = {}
        record["self"] = record
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_malformed_records(self) -> None:
        cases = [
            ([], "record must be a JSON object"),
            ("{}", "record must be a JSON object"),
            (None, "record must be a JSON object"),
            ({1: "a"}, r"object keys must be non-empty strings at \$"),
            ({"": "a"}, r"object keys must be non-empty strings at \$"),
            ({"a": {"b": {2: 1}}}, r"object keys must be non-empty strings at \$\.a\.b"),
            ({"a": (1, 2)}, r"unsupported value type tuple at \$\.a"),
            ({"a": [b"x"]}, r"unsupported value type bytes at \$\.a\[0\]"),
            ({"a": {1, 2}}, "unsupported value type set"),
            ({"a": float("nan")}, r"non-finite number at \$\.a"),
            ({"a": [float("-inf")]}, r"non-finite number at \$\.a\[0\]"),
        ]
        for record, message in cases:
            with self.subTest(record=repr(record)):
                with self.assertRaisesRegex(LogRedactError, message):
                    redact_record(record)  # type: ignore[arg-type]

    def test_malformed_value_under_sensitive_key_still_rejected(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "non-finite number"):
            redact_record({"password": float("inf")})

    def test_error_messages_do_not_leak_values(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"note": "hunter2", "bad": object()})
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)


class TestConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        config = RedactionConfig()
        self.assertEqual(config.placeholder, REDACTED)
        self.assertEqual(config.max_depth, 32)
        self.assertIn("password", config.sensitive_key_fragments)

    def test_max_depth_bounds(self) -> None:
        self.assertEqual(RedactionConfig(max_depth=1).max_depth, 1)
        self.assertEqual(RedactionConfig(max_depth=256).max_depth, 256)
        for bad in (0, -1, 257):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(LogRedactError, "between 1 and 256"):
                    RedactionConfig(max_depth=bad)
        for bad in (True, 3.0, "3", None):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(LogRedactError, "max_depth must be an integer"):
                    RedactionConfig(max_depth=bad)  # type: ignore[arg-type]

    def test_invalid_placeholder(self) -> None:
        for bad in ("", "a\nb", "tab\t", "x\n", None, 1):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(LogRedactError, "placeholder"):
                    RedactionConfig(placeholder=bad)  # type: ignore[arg-type]

    def test_invalid_fragments(self) -> None:
        for bad in (["token"], "token", ("",), ("Token",), ("api_key",), ("token\n",), (1,), ("a", "a")):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(LogRedactError, "sensitive_key_fragments"):
                    RedactionConfig(sensitive_key_fragments=bad)  # type: ignore[arg-type]


class TestJsonLines(unittest.TestCase):
    def test_parse_and_redact_line(self) -> None:
        line = json.dumps({"msg": "user bob@example.com", "password": "hunter2", "n": 1})
        result = redact_json_line(line)
        self.assertEqual(result.to_json(), f'{{"msg":"user {REDACTED}","n":1,"password":"{REDACTED}"}}')
        self.assertEqual(
            result.redactions,
            (Redaction(("msg",), "email"), Redaction(("password",), "sensitive_key")),
        )

    def test_parse_empty_object(self) -> None:
        self.assertEqual(parse_log_line("{}"), {})

    def test_deterministic_output(self) -> None:
        line = '{"z":[{"b":"Bearer abc.def","a":1}],"a":"pwd=x"}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))
        self.assertEqual(redact_json_line(line).to_json(), f'{{"a":"pwd={REDACTED}","z":[{{"a":1,"b":"Bearer {REDACTED}"}}]}}')

    def test_malformed_lines(self) -> None:
        cases = [
            ("", "must not be empty"),
            ('{"a":1}\n', "line breaks"),
            ('{"a":\n1}', "line breaks"),
            ('{"a":1}\r', "line breaks"),
            (' {"a":1}', "leading or trailing whitespace"),
            ('{"a":1} ', "leading or trailing whitespace"),
            ("   ", "leading or trailing whitespace"),
            ("{", "not valid JSON"),
            ('{"a":1}{"b":2}', "not valid JSON"),
            ("{'a':1}", "not valid JSON"),
            ('{"a":1,}', "not valid JSON"),
            ("[1]", "must hold a JSON object"),
            ('"text"', "must hold a JSON object"),
            ("null", "must hold a JSON object"),
            ('{"a":1,"a":2}', "duplicate object keys"),
            ('{"a":{"b":1,"b":1}}', "duplicate object keys"),
            ('{"a":NaN}', "non-standard JSON constant NaN"),
            ('{"a":[-Infinity]}', "non-standard JSON constant -Infinity"),
            ('{"a":1e999}', "outside the finite float range"),
            ('{"a":[-1.5e400]}', "outside the finite float range"),
        ]
        for line, message in cases:
            with self.subTest(line=line):
                with self.assertRaisesRegex(LogRedactError, message):
                    parse_log_line(line)

    def test_too_deep_json_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            parse_log_line('{"a":' + "[" * 100000 + "]" * 100000 + "}")

    def test_empty_key_line_rejected_on_redact(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "non-empty strings"):
            redact_json_line('{"":1}')

    def test_rejects_non_string_line(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "line must be a string"):
            parse_log_line(b"{}")  # type: ignore[arg-type]

    def test_invalid_json_error_hides_content(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            parse_log_line('{"password": hunter2}')
        self.assertNotIn("hunter2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
