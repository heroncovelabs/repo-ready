import json
import unittest

from repo_ready.d30a_log_redact_048 import (
    DEFAULT_PLACEHOLDER,
    LogRedactError,
    Redaction,
    RedactionConfig,
    parse_record,
    redact_json_line,
    redact_json_lines,
    redact_record,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
# Credential-shaped values are assembled from parts so no literal secret is in source.
AWS_KEY = "AKIA" + "ABCD" * 4
STRIPE_KEY = "sk_" + "live_" + "a1B2" * 6
GITHUB_KEY = "ghp_" + "x9Y8" * 9
TOKEN = "abc" + ".def-" + "ghi"


class RedactTextTests(unittest.TestCase):
    def test_bearer_token(self):
        text, counts = redact_text(f"Authorization: Bearer {TOKEN}")
        self.assertEqual(text, f"Authorization: Bearer {R}")
        self.assertEqual(counts, {"bearer_token": 1})

    def test_bearer_is_case_insensitive(self):
        self.assertEqual(redact_text(f"bearer {TOKEN}")[0], f"bearer {R}")

    def test_api_keys(self):
        text, counts = redact_text(f"k1={AWS_KEY} k2 {STRIPE_KEY} k3 {GITHUB_KEY}")
        self.assertEqual(text, f"k1={R} k2 {R} k3 {R}")
        self.assertEqual(counts, {"aws_access_key": 1, "provider_api_key": 2})

    def test_credential_assignment_keeps_name(self):
        text, counts = redact_text("login password=hunter2&user=bob api-key: hunter3")
        self.assertEqual(text, f"login password={R}&user=bob api-key: {R}")
        self.assertEqual(counts, {"credential_assignment": 2})

    def test_email(self):
        text, counts = redact_text("contact alice.smith+ops@example.co.uk now")
        self.assertEqual(text, f"contact {R} now")
        self.assertEqual(counts, {"email": 1})

    def test_url_credentials_before_email(self):
        text, counts = redact_text("db=postgres://admin:hunter2@db.example.com/app")
        self.assertEqual(text, f"db=postgres://{R}@db.example.com/app")
        self.assertEqual(counts, {"url_credentials": 1})

    def test_clean_and_empty_text_unchanged(self):
        self.assertEqual(redact_text("nothing to see"), ("nothing to see", {}))
        self.assertEqual(redact_text(""), ("", {}))

    def test_idempotent(self):
        once, _ = redact_text(f"Bearer {TOKEN} password={TOKEN} x@example.com")
        twice, counts = redact_text(once)
        self.assertEqual(once, twice)
        self.assertEqual(counts, {})

    def test_near_misses_not_redacted(self):
        for text in ("AKIA123", "sk_live_short", "user@localhost", "bearer", "tokenizer ok"):
            self.assertEqual(redact_text(text), (text, {}), text)

    def test_custom_placeholder(self):
        self.assertEqual(redact_text(f"Bearer {TOKEN}", "***")[0], "Bearer ***")

    def test_invalid_arguments(self):
        with self.assertRaises(LogRedactError):
            redact_text(b"bytes")  # type: ignore[arg-type]
        for placeholder in ("", "a\n", "x" * 65, None):
            with self.assertRaises(LogRedactError):
                redact_text("x", placeholder)  # type: ignore[arg-type]


class RedactRecordTests(unittest.TestCase):
    def test_sensitive_keys_and_nested_values(self):
        record = {
            "msg": f"call with Bearer {TOKEN}",
            "Password": "hunter2",
            "headers": {"Set-Cookie": "sid=1", "x": ["ok", "mail bob@example.org"]},
            "level": "info",
            "n": 3,
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "Password": R,
                "headers": {"Set-Cookie": R, "x": ["ok", f"mail {R}"]},
                "level": "info",
                "msg": f"call with Bearer {R}",
                "n": 3,
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("/Password", "sensitive_key"),
                Redaction("/headers/Set-Cookie", "sensitive_key"),
                Redaction("/headers/x/1", "email"),
                Redaction("/msg", "bearer_token"),
            ),
        )
        self.assertEqual(result.total, 4)

    def test_input_not_mutated(self):
        record = {"token": "hunter2", "inner": {"msg": "a@example.com"}}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_sensitive_key_replaces_any_value_type(self):
        result = redact_record({"secret": {"nested": [1, 2]}, "api_key": 42, "token": None})
        self.assertEqual(result.record, {"api_key": R, "secret": R, "token": R})

    def test_already_redacted_not_reported(self):
        result = redact_record({"password": R, "msg": f"password={R}"})
        self.assertEqual(result.redactions, ())

    def test_empty_record(self):
        result = redact_record({})
        self.assertEqual(result.record, {})
        self.assertEqual(result.redactions, ())
        self.assertEqual(result.total, 0)

    def test_scalars_preserved(self):
        record = {"a": True, "b": None, "c": 1.5, "d": -7, "e": [], "f": {}}
        self.assertEqual(redact_record(record).record, record)

    def test_pointer_escaping(self):
        result = redact_record({"a/b": {"c~d": "x@example.com"}})
        self.assertEqual(result.redactions, (Redaction("/a~1b/c~0d", "email"),))

    def test_counts_multiple_matches(self):
        result = redact_record({"msg": "a@example.com b@example.com"})
        self.assertEqual(result.redactions, (Redaction("/msg", "email", 2),))

    def test_deterministic_ordering(self):
        first = redact_record({"b": "x@example.com", "a": f"Bearer {TOKEN}"})
        second = redact_record({"a": f"Bearer {TOKEN}", "b": "x@example.com"})
        self.assertEqual(first, second)
        self.assertEqual(list(first.record), ["a", "b"])

    def test_custom_sensitive_keys(self):
        config = RedactionConfig(sensitive_keys=("ssn", "User-Id"))
        result = redact_record({"ssn": "1", "user_id": "2", "password": "kept"}, config)
        self.assertEqual(result.record, {"password": "kept", "ssn": R, "user_id": R})

    def test_max_depth_boundary(self):
        config = RedactionConfig(max_depth=2)
        self.assertEqual(redact_record({"a": {"b": 1}}, config).record, {"a": {"b": 1}})
        self.assertEqual(redact_record({"a": [1]}, config).record, {"a": [1]})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": {"c": 1}}}, config)
        with self.assertRaises(LogRedactError):
            redact_record({"a": [[1]]}, config)
        flat = RedactionConfig(max_depth=1)
        self.assertEqual(redact_record({"a": 1}, flat).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, flat)

    def test_malformed_records(self):
        bad = [
            [],
            "text",
            None,
            {1: "x"},
            {"a": {2: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": (1, 2)},
            {"a": b"bytes"},
            {"a": {1, 2}},
        ]
        for record in bad:
            with self.assertRaises(LogRedactError, msg=repr(record)):
                redact_record(record)  # type: ignore[arg-type]


class RedactionConfigTests(unittest.TestCase):
    def test_defaults_normalized(self):
        config = RedactionConfig()
        self.assertIn("set_cookie", config.sensitive_keys)
        self.assertEqual(config.placeholder, R)

    def test_keys_normalized(self):
        config = RedactionConfig(sensitive_keys=["X-Api-Token"])
        self.assertEqual(config.sensitive_keys, frozenset({"x_api_token"}))

    def test_empty_sensitive_keys_allowed(self):
        config = RedactionConfig(sensitive_keys=())
        self.assertEqual(redact_record({"password": "kept"}, config).record, {"password": "kept"})

    def test_invalid_sensitive_keys(self):
        for keys in ("password", b"pw", 5, [""], ["a b"], ["x" * 65], [None], ["pw\n"], ["."], ["-a"], ["_"]):
            with self.assertRaises(LogRedactError, msg=repr(keys)):
                RedactionConfig(sensitive_keys=keys)  # type: ignore[arg-type]

    def test_invalid_placeholder(self):
        self.assertEqual(RedactionConfig(placeholder="x" * 64).placeholder, "x" * 64)
        for placeholder in ("", " ", "\t", "a\n", " x", "x ", "\x85", "\N{LINE SEPARATOR}", "x" * 65, 1):
            with self.assertRaises(LogRedactError, msg=repr(placeholder)):
                RedactionConfig(placeholder=placeholder)  # type: ignore[arg-type]

    def test_max_depth_bounds(self):
        self.assertEqual(RedactionConfig(max_depth=1).max_depth, 1)
        self.assertEqual(RedactionConfig(max_depth=64).max_depth, 64)
        for depth in (0, -1, 65, True, 2.0, "3", None):
            with self.assertRaises(LogRedactError, msg=repr(depth)):
                RedactionConfig(max_depth=depth)  # type: ignore[arg-type]


class JsonLineTests(unittest.TestCase):
    def test_canonical_output(self):
        line = json.dumps({"z": "café", "msg": f"Bearer {TOKEN}", "user": "bob@example.com"})
        self.assertEqual(redact_json_line(line), f'{{"msg":"Bearer {R}","user":"{R}","z":"café"}}')

    def test_surrounding_spaces_allowed(self):
        self.assertEqual(redact_json_line('  {"a": 1}  '), '{"a":1}')

    def test_malformed_lines(self):
        bad = [
            "",
            "   ",
            '{"a": 1}\n',
            '{"a":\n1}',
            '{"a": 1}\r',
            "[1, 2]",
            '"text"',
            "{",
            '{"a": 1} extra',
            '{"a": 1, "a": 2}',
            '{"a": {"b": 1, "b": 2}}',
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": -Infinity}',
            None,
            b'{"a": 1}',
        ]
        for line in bad:
            with self.assertRaises(LogRedactError, msg=repr(line)):
                redact_json_line(line)  # type: ignore[arg-type]

    def test_deeply_nested_line_rejected(self):
        with self.assertRaises(LogRedactError):
            parse_record('{"a":' * 100000 + "1" + "}" * 100000)
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a":' * 40 + "1" + "}" * 40)

    def test_lines_in_order(self):
        lines = ['{"token": "hunter2"}', '{"msg": "ok"}']
        self.assertEqual(redact_json_lines(lines), [f'{{"token":"{R}"}}', '{"msg":"ok"}'])

    def test_empty_lines_sequence(self):
        self.assertEqual(redact_json_lines([]), [])

    def test_lines_error_names_index(self):
        with self.assertRaisesRegex(LogRedactError, r"^line 1: "):
            redact_json_lines(['{"a": 1}', ""])

    def test_lines_must_be_sequence(self):
        for lines in ('{"a": 1}', b"{}", None, iter(["{}"])):
            with self.assertRaises(LogRedactError, msg=repr(lines)):
                redact_json_lines(lines)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
