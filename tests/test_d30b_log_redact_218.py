import copy
import dataclasses
import unittest

from repo_ready.d30b_log_redact_218 import (
    DEFAULT_PLACEHOLDER,
    MAX_DEPTH,
    MAX_PLACEHOLDER_LENGTH,
    LogRedactError,
    Redaction,
    RedactionResult,
    redact_json_line,
    redact_record,
)

R = DEFAULT_PLACEHOLDER
# Credential-shaped values are assembled from parts so no full literal exists.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "x1" * 18
STRIPE_KEY = "sk" + "_live_" + "Ab3" * 6
BEARER = "eyJ" + "hbGciOi" + ".payload.sig"


def nested(depth: int) -> dict:
    """A record whose innermost object sits ``depth`` objects deep."""
    record: dict = {"msg": "leaf"}
    for _ in range(depth - 1):
        record = {"child": record}
    return record


class TestHappyPaths(unittest.TestCase):
    def test_clean_record_unchanged(self) -> None:
        record = {"level": "info", "msg": "started", "count": 3, "ok": True, "ratio": 0.5, "x": None}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.redactions, ())
        self.assertEqual(result.total, 0)

    def test_sensitive_keys_replaced_whatever_type(self) -> None:
        record = {
            "Password": "hunter2",
            "api-key": 12345,
            "Authorization": {"scheme": "basic"},
            "token": ["a", "b"],
            "user": "bob",
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"Authorization": R, "Password": R, "api-key": R, "token": R, "user": "bob"},
        )
        self.assertEqual(
            [r.path for r in result.redactions],
            ["/Authorization", "/Password", "/api-key", "/token"],
        )
        self.assertTrue(all(r.kind == "sensitive_key" for r in result.redactions))

    def test_bearer_token(self) -> None:
        result = redact_record({"msg": f"header bearer {BEARER} sent"})
        self.assertEqual(result.record["msg"], f"header bearer {R} sent")
        self.assertEqual(result.redactions, (Redaction("/msg", "bearer_token", 1),))

    def test_api_keys(self) -> None:
        text = f"aws={AWS_KEY}, gh {GITHUB_TOKEN} stripe {STRIPE_KEY}"
        result = redact_record({"msg": text})
        self.assertEqual(result.record["msg"], f"aws={R}, gh {R} stripe {R}")
        self.assertEqual(result.redactions, (Redaction("/msg", "api_key", 3),))

    def test_credential_assignments(self) -> None:
        result = redact_record({"msg": "login password=hunter2&next=/home db_secret: s3cr3t"})
        self.assertEqual(result.record["msg"], f"login password={R}&next=/home db_secret: {R}")
        self.assertEqual(result.redactions, (Redaction("/msg", "credential", 2),))

    def test_email(self) -> None:
        result = redact_record({"msg": "mail alice.smith+ops@mail.example.co.uk now"})
        self.assertEqual(result.record["msg"], f"mail {R} now")
        self.assertEqual(result.redactions, (Redaction("/msg", "email", 1),))

    def test_url_credentials_not_reported_as_email(self) -> None:
        result = redact_record({"dsn": "postgres://admin:hunter2@db.example.com/app"})
        self.assertEqual(result.record["dsn"], f"postgres://{R}@db.example.com/app")
        self.assertEqual(result.redactions, (Redaction("/dsn", "url_credentials", 1),))

    def test_credential_holding_bearer_token(self) -> None:
        result = redact_record({"msg": f"token: Bearer {BEARER}"})
        self.assertEqual(result.record["msg"], f"token: Bearer {R}")
        self.assertEqual(result.redactions, (Redaction("/msg", "bearer_token", 1),))

    def test_nested_paths_and_pointer_escaping(self) -> None:
        record = {"ctx": {"a/b": ["ok", "to bob@example.com"], "x~y": {"secret": "s"}}}
        result = redact_record(record)
        self.assertEqual(
            result.redactions,
            (
                Redaction("/ctx/a~1b/1", "email", 1),
                Redaction("/ctx/x~0y/secret", "sensitive_key", 1),
            ),
        )
        self.assertEqual(result.record["ctx"]["a/b"], ["ok", f"to {R}"])

    def test_custom_placeholder(self) -> None:
        result = redact_record({"password": "p", "msg": "x@example.org"}, placeholder="***")
        self.assertEqual(result.record, {"msg": "***", "password": "***"})

    def test_input_not_modified(self) -> None:
        record = {"password": "hunter2", "ctx": {"msg": "bob@example.com"}}
        snapshot = copy.deepcopy(record)
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_json_line(self) -> None:
        result = redact_json_line('{"msg":"from bob@example.com","b":1,"password":"hunter2"}')
        self.assertEqual(result.to_json(), f'{{"b":1,"msg":"from {R}","password":"{R}"}}')
        self.assertEqual(result.total, 2)

    def test_to_json_keeps_unicode(self) -> None:
        self.assertEqual(redact_record({"msg": "héllo"}).to_json(), '{"msg":"héllo"}')


class TestEdgeCases(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))
        self.assertEqual(redact_json_line("{}").to_json(), "{}")

    def test_empty_containers_and_strings(self) -> None:
        record = {"a": "", "b": [], "c": {}}
        self.assertEqual(redact_record(record).record, record)

    def test_output_keys_sorted(self) -> None:
        result = redact_record({"z": 1, "a": {"y": 2, "b": 3}})
        self.assertEqual(list(result.record), ["a", "z"])
        self.assertEqual(list(result.record["a"]), ["b", "y"])

    def test_redaction_order_deterministic(self) -> None:
        record = {"z": "bob@example.com", "a": [f"Bearer {BEARER} a@example.com", "pwd=x"]}
        first = redact_record(record)
        self.assertEqual(first, redact_record(dict(reversed(list(record.items())))))
        self.assertEqual(
            first.redactions,
            (
                Redaction("/a/0", "bearer_token", 1),
                Redaction("/a/0", "email", 1),
                Redaction("/a/1", "credential", 1),
                Redaction("/z", "email", 1),
            ),
        )

    def test_idempotent(self) -> None:
        record = {
            "password": "p",
            "msg": f"Bearer {BEARER} password=x https://u:p@h.io bob@example.com {AWS_KEY}",
        }
        once = redact_record(record)
        twice = redact_record(once.record)
        self.assertEqual(twice.record, once.record)
        self.assertEqual(twice.redactions, ())

    def test_near_misses_not_redacted(self) -> None:
        text = "bearer of news, AKIA123, user@localhost, mytoken=abc, https://h.io/a@b"
        self.assertEqual(redact_record({"msg": text}).record["msg"], text)

    def test_depth_boundary(self) -> None:
        self.assertEqual(redact_record(nested(MAX_DEPTH)).redactions, ())
        with self.assertRaises(LogRedactError):
            redact_record(nested(MAX_DEPTH + 1))

    def test_depth_counted_under_sensitive_key(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"secret": nested(MAX_DEPTH)})

    def test_placeholder_length_boundary(self) -> None:
        longest = "x" * MAX_PLACEHOLDER_LENGTH
        self.assertEqual(redact_record({"token": 1}, placeholder=longest).record, {"token": longest})
        with self.assertRaises(LogRedactError):
            redact_record({}, placeholder=longest + "x")

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.redactions = ()  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, record: object) -> LogRedactError:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record(record)  # type: ignore[arg-type]
        self.assertIsInstance(ctx.exception, ValueError)
        return ctx.exception

    def test_non_object_records(self) -> None:
        for record in (None, [], "text", 1, (("a", 1),)):
            with self.subTest(record=record):
                self.assert_invalid(record)

    def test_non_string_keys(self) -> None:
        self.assert_invalid({1: "x"})
        self.assert_invalid({"ctx": {None: "x"}})
        self.assert_invalid({"secret": {1: "x"}})

    def test_unsupported_values(self) -> None:
        for value in ((1, 2), {1, 2}, b"bytes", object()):
            with self.subTest(value=value):
                self.assert_invalid({"v": value})
                self.assert_invalid({"v": [value]})
                self.assert_invalid({"password": value})

    def test_non_finite_numbers(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assert_invalid({"v": value})
                self.assert_invalid({"token": [value]})

    def test_error_does_not_leak_values(self) -> None:
        error = self.assert_invalid({"ctx": {"note": "hunter2", "bad": float("nan")}})
        self.assertNotIn("hunter2", str(error))

    def test_invalid_placeholders(self) -> None:
        for placeholder in ("", "a\nb", "tab\t", "\x7f", None, 5):
            with self.subTest(placeholder=placeholder):
                with self.assertRaises(LogRedactError):
                    redact_record({}, placeholder=placeholder)  # type: ignore[arg-type]
                with self.assertRaises(LogRedactError):
                    redact_json_line("{}", placeholder=placeholder)  # type: ignore[arg-type]

    def test_invalid_json_lines(self) -> None:
        lines = (
            "",
            " ",
            "{}\n",
            "\n{}",
            " {}",
            "{} ",
            '{"a":\n1}',
            "{",
            "[]",
            '"text"',
            "null",
            "1",
            '{"a":1}{"b":2}',
            '{"a":1,"a":2}',
            '{"x":{"a":1,"a":1}}',
            '{"a":NaN}',
            '{"a":-Infinity}',
            "[" * 100000 + "]" * 100000,
        )
        for line in lines:
            with self.subTest(line=line[:20]):
                with self.assertRaises(LogRedactError):
                    redact_json_line(line)

    def test_non_string_line(self) -> None:
        for line in (None, b"{}", {}):
            with self.subTest(line=line):
                with self.assertRaises(LogRedactError):
                    redact_json_line(line)  # type: ignore[arg-type]

    def test_json_line_depth_boundary(self) -> None:
        ok = '{"a":' * (MAX_DEPTH - 1) + "{}" + "}" * (MAX_DEPTH - 1)
        self.assertEqual(redact_json_line(ok).redactions, ())
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a":' + ok + "}")


if __name__ == "__main__":
    unittest.main()
