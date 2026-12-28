import json
import unittest

from repo_ready.d28f_log_redact_208 import (
    DEFAULT_MAX_DEPTH,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionResult,
    redact_json_line,
    redact_json_lines,
    redact_record,
    redact_text,
)

# Credential-shaped values are assembled from parts so no full literal sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234567890"
BEARER = "abc" + ".def-" + "ghi="


class TestRedactText(unittest.TestCase):
    def test_bearer_token_keeps_scheme(self) -> None:
        text, hits = redact_text("Authorization: Bearer " + BEARER + " ok")
        self.assertEqual(text, "Authorization: Bearer " + REDACTED + " ok")
        self.assertEqual(hits, (("bearer-token", 1),))

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer " + BEARER)[0], "bearer " + REDACTED)

    def test_api_key_shapes(self) -> None:
        for rule, secret in (
            ("aws-access-key-id", AWS_KEY),
            ("github-token", GITHUB_TOKEN),
            ("slack-token", SLACK_TOKEN),
        ):
            with self.subTest(rule=rule):
                self.assertEqual(redact_text(f"key {secret} used"), (f"key {REDACTED} used", ((rule, 1),)))

    def test_short_lookalikes_are_kept(self) -> None:
        for text in ("AKIA" + "AB", "ghp_short", "xoxb-1"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (text, ()))

    def test_email(self) -> None:
        text, hits = redact_text("contact alice.smith+logs@mail.example.org today")
        self.assertEqual(text, f"contact {REDACTED} today")
        self.assertEqual(hits, (("email", 1),))

    def test_url_credentials_keep_user_and_host(self) -> None:
        text, hits = redact_text("dsn=postgres://app:hunter2@db.internal:5432/main")
        self.assertEqual(text, f"dsn=postgres://app:{REDACTED}@db.internal:5432/main")
        self.assertEqual(hits, (("url-credentials", 1),))

    def test_credential_pairs(self) -> None:
        text, hits = redact_text("login password=hunter2&access_token: s3cr3t, API-KEY=xyz pwd='p'")
        self.assertEqual(text, f"login password={REDACTED}&access_token: {REDACTED}, API-KEY={REDACTED} pwd='p'")
        self.assertEqual(hits, (("credential-pair", 3),))

    def test_credential_pair_does_not_double_redact_bearer(self) -> None:
        text, hits = redact_text("token: Bearer " + BEARER)
        self.assertEqual(text, "token: Bearer " + REDACTED)
        self.assertEqual(hits, (("bearer-token", 1),))

    def test_multiple_rules_reported_in_rule_order(self) -> None:
        text, hits = redact_text(f"bob@example.com used {AWS_KEY} and {AWS_KEY}")
        self.assertEqual(text, f"{REDACTED} used {REDACTED} and {REDACTED}")
        self.assertEqual(hits, (("aws-access-key-id", 2), ("email", 1)))

    def test_empty_and_clean_text(self) -> None:
        self.assertEqual(redact_text(""), ("", ()))
        self.assertEqual(redact_text("request finished in 12ms"), ("request finished in 12ms", ()))

    def test_is_idempotent(self) -> None:
        once, _ = redact_text(f"Bearer {BEARER} password=hunter2 a@b.io")
        self.assertEqual(redact_text(once), (once, ()))

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"Bearer x"):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_text(value)


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": "user bob@example.com logged in",
            "level": "info",
            "http": {"headers": {"Authorization": "Bearer " + BEARER, "Accept": "*/*"}, "status": 200},
            "user": {"password": "hunter2", "id": 7},
            "tags": ["a", f"key={AWS_KEY}"],
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertTrue(result.changed)
        self.assertEqual(
            result.record,
            {
                "http": {"headers": {"Accept": "*/*", "Authorization": REDACTED}, "status": 200},
                "level": "info",
                "msg": f"user {REDACTED} logged in",
                "tags": ["a", f"key={REDACTED}"],
                "user": {"id": 7, "password": REDACTED},
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction(path=("http", "headers", "Authorization"), rule="secret-key"),
                Redaction(path=("msg",), rule="email"),
                Redaction(path=("tags", 1), rule="aws-access-key-id"),
                Redaction(path=("user", "password"), rule="secret-key"),
            ),
        )
        # Input is left untouched.
        self.assertEqual(record["user"]["password"], "hunter2")

    def test_output_keys_are_sorted(self) -> None:
        result = redact_record({"b": 1, "a": {"d": 2, "c": 3}})
        self.assertEqual(list(result.record), ["a", "b"])
        self.assertEqual(list(result.record["a"]), ["c", "d"])

    def test_is_deterministic_regardless_of_key_order(self) -> None:
        first = redact_record({"x": "a@b.io", "password": "p", "y": "c@d.io"})
        second = redact_record({"y": "c@d.io", "password": "p", "x": "a@b.io"})
        self.assertEqual(first, second)

    def test_secret_key_variants(self) -> None:
        keys = ["api_key", "X-Api-Key", "clientSecret", "refresh_token", "Cookie", "aws_credentials", "PRIVATE_KEY"]
        result = redact_record({key: "value" for key in keys})
        self.assertEqual(result.record, {key: REDACTED for key in keys})
        self.assertEqual([r.rule for r in result.redactions], ["secret-key"] * len(keys))

    def test_secret_key_redacts_any_value_type(self) -> None:
        result = redact_record({"token": {"nested": [1, 2]}, "secret": None, "password": 0})
        self.assertEqual(result.record, {"password": REDACTED, "secret": REDACTED, "token": REDACTED})

    def test_similar_non_secret_keys_are_kept(self) -> None:
        record = {"token_count": 5, "password_policy": "strong", "secretary": "Ann"}
        self.assertEqual(redact_record(record), RedactionResult(record=record, redactions=()))

    def test_extra_secret_keys(self) -> None:
        result = redact_record({"SSN": "123", "ssn_hint": "x"}, extra_secret_keys=["ssn"])
        self.assertEqual(result.record, {"SSN": REDACTED, "ssn_hint": "x"})

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, redactions=()))
        self.assertFalse(result.changed)

    def test_scalars_pass_through_and_tuples_become_lists(self) -> None:
        record = {"ok": True, "n": None, "f": 1.5, "i": -3, "t": ("x", 1)}
        self.assertEqual(redact_record(record).record, {"f": 1.5, "i": -3, "n": None, "ok": True, "t": ["x", 1]})

    def test_pointer(self) -> None:
        self.assertEqual(Redaction(path=("a/b", "c~d", 0), rule="email").pointer, "/a~1b/c~0d/0")
        self.assertEqual(Redaction(path=(), rule="email").pointer, "")

    def test_max_depth_boundary(self) -> None:
        self.assertEqual(redact_record({"a": {"b": "x"}}, max_depth=2).record, {"a": {"b": "x"}})
        self.assertEqual(redact_record({"a": ["x"]}, max_depth=2).record, {"a": ["x"]})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": {"c": 1}}}, max_depth=2)
        with self.assertRaises(LogRedactError):
            redact_record({"a": [[1]]}, max_depth=2)
        self.assertEqual(redact_record({"a": 1}, max_depth=1).record, {"a": 1})

    def test_default_max_depth(self) -> None:
        deep: dict = {}
        node = deep
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        redact_record(deep)
        node["n"] = {}
        with self.assertRaises(LogRedactError):
            redact_record(deep)

    def test_rejects_malformed_records(self) -> None:
        cases = [
            [],
            "{}",
            None,
            {1: "x"},
            {"a": {2: "x"}},
            {"a": object()},
            {"a": b"bytes"},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"password": {"x": object()}},
        ]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_invalid_options(self) -> None:
        cases = [
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": True},
            {"max_depth": 2.0},
            {"extra_secret_keys": "ssn"},
            {"extra_secret_keys": [3]},
            {"extra_secret_keys": ["--"]},
            {"extra_secret_keys": None},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                redact_record({}, **kwargs)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path_is_compact_and_sorted(self) -> None:
        line = json.dumps({"msg": "mail bob@example.com", "api_key": "k", "level": "warn", "café": "ü"})
        self.assertEqual(
            redact_json_line(line),
            '{"api_key":"[REDACTED]","café":"ü","level":"warn","msg":"mail [REDACTED]"}',
        )

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("  {}  "), "{}")

    def test_options_are_forwarded(self) -> None:
        self.assertEqual(redact_json_line('{"ssn": "1"}', extra_secret_keys=["SSN"]), '{"ssn":"[REDACTED]"}')
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": {"b": 1}}', max_depth=1)

    def test_rejects_malformed_lines(self) -> None:
        cases = [
            "",
            "   ",
            "{not json",
            "[1, 2]",
            '"text"',
            "null",
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": 1, "a": 2}',
            '{"a": {"b": 1, "b": 2}}',
            None,
            b"{}",
        ]
        for line in cases:
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)


class TestRedactJsonLines(unittest.TestCase):
    def test_multiple_lines_and_blank_lines(self) -> None:
        text = '{"b": 1, "a": "x@y.io"}\n\n   \r\n{"password": "hunter2"}\n'
        self.assertEqual(redact_json_lines(text), '{"a":"[REDACTED]","b":1}\n{"password":"[REDACTED]"}\n')

    def test_empty_input(self) -> None:
        self.assertEqual(redact_json_lines(""), "")
        self.assertEqual(redact_json_lines("\n \n"), "")

    def test_error_reports_line_number(self) -> None:
        with self.assertRaisesRegex(LogRedactError, r"^line 3: "):
            redact_json_lines('{}\n\n{"a": \n')

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_lines(None)
        with self.assertRaises(LogRedactError):
            redact_json_lines("{}", extra_secret_keys=[""])

    def test_is_deterministic(self) -> None:
        text = '{"z": "Bearer tok", "a": [1, "pwd=p"]}\n'
        self.assertEqual(redact_json_lines(text), redact_json_lines(text))
        self.assertEqual(redact_json_lines(text), '{"a":[1,"pwd=[REDACTED]"],"z":"Bearer [REDACTED]"}\n')


if __name__ == "__main__":
    unittest.main()
