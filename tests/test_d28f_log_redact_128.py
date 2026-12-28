import json
import unittest

from repo_ready.d28f_log_redact_128 import (
    EMAIL_REPLACEMENT,
    REDACTED,
    RedactionReport,
    redact_json_line,
    redact_record,
    redact_text,
)


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_redacted(self) -> None:
        self.assertEqual(
            redact_text("Authorization: Bearer abc.def-123"),
            f"Authorization: Bearer {REDACTED}",
        )

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer XYZ"), f"Bearer {REDACTED}")

    def test_key_value_api_key_is_redacted(self) -> None:
        self.assertEqual(redact_text("api_key=supersecret123 ok"), f"api_key={REDACTED} ok")
        self.assertEqual(redact_text('password: "hunter2"'), f'password: "{REDACTED}"')

    def test_prefixed_key_is_redacted(self) -> None:
        self.assertEqual(redact_text("key sk-abcdefghij1234 used"), f"key {REDACTED} used")

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail alice@example.com now"), f"mail {EMAIL_REPLACEMENT} now")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(redact_text("nothing to see here"), "nothing to see here")

    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_report_counts(self) -> None:
        report = RedactionReport()
        redact_text("Bearer tok1 and a@b.io and password=pw", report)
        self.assertEqual(report.bearer_tokens, 1)
        self.assertEqual(report.emails, 1)
        self.assertEqual(report.api_keys, 1)
        self.assertEqual(report.total, 3)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(42)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_nested_record_redacted(self) -> None:
        record = {
            "msg": "login for bob@corp.org",
            "headers": {"authorization": "Bearer tok123", "accept": "json"},
            "events": ["sent api_key=AAA111", "ok"],
        }
        redacted, report = redact_record(record)
        self.assertEqual(
            redacted,
            {
                "events": [f"sent api_key={REDACTED}", "ok"],
                "headers": {"accept": "json", "authorization": REDACTED},
                "msg": f"login for {EMAIL_REPLACEMENT}",
            },
        )
        self.assertEqual(report.credential_fields, 1)
        self.assertEqual(report.emails, 1)
        self.assertEqual(report.api_keys, 1)
        self.assertEqual(report.fields, ["headers.authorization"])

    def test_input_not_mutated(self) -> None:
        record = {"token": "t", "nested": {"msg": "a@b.io"}}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_output_keys_sorted(self) -> None:
        redacted, _ = redact_record({"z": 1, "a": {"y": 2, "b": 3}})
        self.assertEqual(list(redacted), ["a", "z"])
        self.assertEqual(list(redacted["a"]), ["b", "y"])

    def test_empty_record(self) -> None:
        redacted, report = redact_record({})
        self.assertEqual(redacted, {})
        self.assertEqual(report.total, 0)

    def test_none_credential_value_kept(self) -> None:
        redacted, report = redact_record({"password": None})
        self.assertEqual(redacted, {"password": None})
        self.assertEqual(report.credential_fields, 0)

    def test_credential_field_with_number_is_redacted(self) -> None:
        redacted, report = redact_record({"secret": 12345, "count": 12345})
        self.assertEqual(redacted, {"count": 12345, "secret": REDACTED})
        self.assertEqual(report.credential_fields, 1)

    def test_list_with_one_unlike_item(self) -> None:
        redacted, report = redact_record({"items": [1, "x@y.io", None, True, "plain"]})
        self.assertEqual(redacted, {"items": [1, EMAIL_REPLACEMENT, None, True, "plain"]})
        self.assertEqual(report.emails, 1)

    def test_two_rules_apply_in_one_string(self) -> None:
        redacted, report = redact_record({"msg": "Bearer tok9 for a@b.io with api_key=k1"})
        self.assertEqual(redacted["msg"], f"Bearer {REDACTED} for {EMAIL_REPLACEMENT} with api_key={REDACTED}")
        self.assertEqual((report.bearer_tokens, report.emails, report.api_keys), (1, 1, 1))

    def test_scalars_pass_through(self) -> None:
        record = {"n": 3, "f": 1.5, "b": True, "z": None}
        redacted, _ = redact_record(record)
        self.assertEqual(redacted, record)

    def test_tuple_becomes_list(self) -> None:
        redacted, _ = redact_record({"items": ("a@b.io", 2)})
        self.assertEqual(redacted, {"items": [EMAIL_REPLACEMENT, 2]})

    def test_deterministic(self) -> None:
        record = {"msg": "x a@b.io", "token": "t"}
        self.assertEqual(redact_record(record)[0], redact_record(dict(reversed(record.items())))[0])

    def test_rejects_non_mapping(self) -> None:
        for bad in ([], "text", None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_rejects_non_string_keys(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_rejects_unsupported_value(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"obj": object()})

    def test_rejects_too_deep_nesting(self) -> None:
        record: dict = {}
        current = record
        for _ in range(60):
            current["n"] = {}
            current = current["n"]
        with self.assertRaises(ValueError):
            redact_record(record)

    def test_report_defaults_are_zero(self) -> None:
        report = RedactionReport()
        self.assertEqual((report.bearer_tokens, report.api_keys, report.emails, report.credential_fields), (0, 0, 0, 0))
        self.assertEqual(report.fields, [])
        self.assertEqual(report.total, 0)


class TestRedactJsonLine(unittest.TestCase):
    def test_redacts_json_line(self) -> None:
        line = json.dumps({"level": "info", "password": "p", "msg": "hi bob@x.io"})
        self.assertEqual(
            redact_json_line(line),
            '{"level":"info","msg":"hi [EMAIL]","password":"[REDACTED]"}',
        )

    def test_rejects_empty_line(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_rejects_invalid_json(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line("{not json")

    def test_rejects_non_object_json(self) -> None:
        for bad in ("[1, 2]", '"text"', "3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_line(b"{}")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
