import dataclasses
import json
import unittest

from repo_ready.d28f_log_redact_038 import (
    DEFAULT_MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_records,
)

# Token-shaped values are assembled from parts so no full credential literal is in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xox" + "b-" + "1234-abcd-5678"
SK_KEY = "sk" + "-" + "Zz9" * 8
BEARER_VALUE = "eyJ" + "hbGci" + ".payload.sig"


def nested(depth: int) -> dict:
    record: dict = {}
    for _ in range(depth - 1):
        record = {"n": record}
    return record


class TestHappyPaths(unittest.TestCase):
    def test_clean_record_is_unchanged(self) -> None:
        record = {"level": "info", "msg": "started", "pid": 42, "ok": True, "ratio": 0.5, "extra": None}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.paths, ())
        self.assertEqual(result.counts, ())
        self.assertFalse(result.redacted)

    def test_sensitive_keys_replaced_wholesale(self) -> None:
        record = {
            "password": "hunter2",
            "API-Key": 12345,
            "Authorization": "Basic abc",
            "session_token": ["a", "b"],
            "clientSecret": {"x": 1},
            "user": "bob",
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "API-Key": REDACTED,
                "Authorization": REDACTED,
                "clientSecret": REDACTED,
                "password": REDACTED,
                "session_token": REDACTED,
                "user": "bob",
            },
        )
        self.assertEqual(
            result.paths,
            ('$["API-Key"]', "$.Authorization", "$.clientSecret", "$.password", "$.session_token"),
        )
        self.assertEqual(result.counts, (("sensitive-key", 5),))

    def test_null_under_sensitive_key_is_kept(self) -> None:
        result = redact_record({"password": None})
        self.assertEqual(result.record, {"password": None})
        self.assertFalse(result.redacted)

    def test_bearer_token_in_text(self) -> None:
        result = redact_record({"header": f"Authorization: Bearer {BEARER_VALUE}"})
        self.assertEqual(result.record["header"], f"Authorization: Bearer {REDACTED}")
        self.assertEqual(result.counts, (("bearer", 1),))
        self.assertEqual(result.paths, ("$.header",))

    def test_bearer_is_case_insensitive(self) -> None:
        result = redact_record({"msg": "got bearer abc.def=="})
        self.assertEqual(result.record["msg"], f"got bearer {REDACTED}")

    def test_api_key_shapes(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, SK_KEY):
            with self.subTest(key=key[:4]):
                result = redact_record({"msg": f"using {key} now"})
                self.assertEqual(result.record["msg"], f"using {REDACTED} now")
                self.assertEqual(result.counts, (("api-key", 1),))

    def test_short_lookalikes_are_not_api_keys(self) -> None:
        result = redact_record({"msg": "AKIA123 sk-short ghp_abc"})
        self.assertFalse(result.redacted)

    def test_email_addresses(self) -> None:
        result = redact_record({"msg": "mail alice.smith+ops@example.co.uk and bob@test.io"})
        self.assertEqual(result.record["msg"], f"mail {REDACTED} and {REDACTED}")
        self.assertEqual(result.counts, (("email", 2),))

    def test_credential_assignments(self) -> None:
        result = redact_record({"msg": "retry password=hunter2 db_token: 'abc123' user=bob"})
        self.assertEqual(result.record["msg"], f"retry password={REDACTED} db_token: '{REDACTED}' user=bob")
        self.assertEqual(result.counts, (("credential", 2),))

    def test_credential_in_query_string(self) -> None:
        result = redact_record({"url": "/cb?api_key=abc&page=2"})
        self.assertEqual(result.record["url"], f"/cb?api_key={REDACTED}&page=2")

    def test_url_credentials_keep_user_and_host(self) -> None:
        result = redact_record({"dsn": "postgres://admin:hunter2@db.example.com:5432/app"})
        self.assertEqual(result.record["dsn"], f"postgres://admin:{REDACTED}@db.example.com:5432/app")
        self.assertEqual(result.counts, (("url-credential", 1),))

    def test_multiple_rules_in_one_string(self) -> None:
        text = f"to ops@example.com Bearer {BEARER_VALUE} key {AWS_KEY}"
        result = redact_record({"msg": text})
        self.assertEqual(result.record["msg"], f"to {REDACTED} Bearer {REDACTED} key {REDACTED}")
        self.assertEqual(result.counts, (("api-key", 1), ("bearer", 1), ("email", 1)))
        self.assertEqual(result.paths, ("$.msg",))

    def test_nested_structures_and_paths(self) -> None:
        record = {
            "ctx": {"user": {"email": "a@example.com", "id": 7}},
            "events": [{"note": "fine"}, {"note": "x@example.org"}, "password=hunter2"],
        }
        result = redact_record(record)
        self.assertEqual(result.record["ctx"], {"user": {"email": REDACTED, "id": 7}})
        self.assertEqual(result.record["events"], [{"note": "fine"}, {"note": REDACTED}, f"password={REDACTED}"])
        self.assertEqual(result.paths, ("$.ctx.user.email", "$.events[1].note", "$.events[2]"))

    def test_tuples_become_lists(self) -> None:
        result = redact_record({"items": ("a", "b@example.com")})
        self.assertEqual(result.record, {"items": ["a", REDACTED]})

    def test_custom_placeholder_and_extra_keys(self) -> None:
        config = RedactionConfig(placeholder="***", extra_sensitive_keys=("ssn", "Card-Number"))
        result = redact_record({"SSN": "123", "card_number": 4111, "msg": "x@example.com"}, config)
        self.assertEqual(result.record, {"SSN": "***", "card_number": "***", "msg": "***"})
        self.assertEqual(result.counts, (("email", 1), ("sensitive-key", 2)))

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "hunter2", "ctx": {"msg": "a@example.com"}, "list": ["b@example.com"]}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)


class TestDeterminism(unittest.TestCase):
    def test_keys_emitted_sorted(self) -> None:
        result = redact_record({"b": 1, "a": {"z": 1, "y": 2}, "c": "q@example.com"})
        self.assertEqual(list(result.record), ["a", "b", "c"])
        self.assertEqual(list(result.record["a"]), ["y", "z"])

    def test_insertion_order_does_not_matter(self) -> None:
        a = redact_record({"token": "t", "email": "a@example.com", "msg": "ok"})
        b = redact_record({"msg": "ok", "email": "a@example.com", "token": "t"})
        self.assertEqual(a, b)
        self.assertEqual(list(a.record), list(b.record))

    def test_repeated_runs_identical(self) -> None:
        record = {"msg": f"Bearer {BEARER_VALUE} {AWS_KEY}", "password": "hunter2"}
        self.assertEqual(redact_record(record), redact_record(record))

    def test_redaction_is_idempotent(self) -> None:
        record = {
            "password": "hunter2",
            "msg": f"password=hunter2 Bearer {BEARER_VALUE} mysql://u:p@h a@example.com",
        }
        first = redact_record(record)
        second = redact_record(first.record)
        self.assertEqual(second.record, first.record)
        self.assertEqual(second.paths, ())
        self.assertEqual(second.counts, ())

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        self.assertIsInstance(result, RedactionResult)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.paths = ("$.x",)  # type: ignore[misc]


class TestEdgeCases(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, (), ()))

    def test_empty_strings_and_containers(self) -> None:
        record = {"msg": "", "list": [], "obj": {}, "password": ""}
        result = redact_record(record)
        self.assertEqual(result.record, {"list": [], "msg": "", "obj": {}, "password": REDACTED})

    def test_placeholder_value_under_sensitive_key_not_counted(self) -> None:
        result = redact_record({"password": REDACTED})
        self.assertFalse(result.redacted)

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=3)
        self.assertEqual(redact_record(nested(3), config).record, nested(3))
        with self.assertRaises(LogRedactError) as ctx:
            redact_record(nested(4), config)
        self.assertEqual(str(ctx.exception), "$.n.n.n exceeds max_depth 3")

    def test_max_depth_one_allows_flat_record_only(self) -> None:
        config = RedactionConfig(max_depth=1)
        self.assertEqual(redact_record({"a": 1}, config).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, config)

    def test_max_depth_applies_under_sensitive_keys(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"secret": nested(2)}, RedactionConfig(max_depth=2))

    def test_default_max_depth(self) -> None:
        self.assertEqual(RedactionConfig().max_depth, DEFAULT_MAX_DEPTH)
        redact_record(nested(DEFAULT_MAX_DEPTH))
        with self.assertRaises(LogRedactError):
            redact_record(nested(DEFAULT_MAX_DEPTH + 1))

    def test_numeric_boundaries_pass_through(self) -> None:
        record = {"big": 2**63, "neg": -1, "zero": 0, "tiny": 5e-324, "max": 1.7976931348623157e308}
        self.assertEqual(redact_record(record).record, record)

    def test_non_identifier_keys_quoted_in_paths(self) -> None:
        result = redact_record({"a b": "x@example.com", "": "y@example.com"})
        self.assertEqual(result.paths, ('$[""]', '$["a b"]'))


class TestInvalidInput(unittest.TestCase):
    def assert_error(self, record: object, message: str) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record(record)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_mapping_record(self) -> None:
        for record in (None, [], "password=hunter2", 3):
            with self.subTest(record=record):
                self.assert_error(record, "record must be a JSON object")

    def test_non_string_key(self) -> None:
        self.assert_error({"ctx": {1: "a"}}, "$.ctx has a non-string key")

    def test_unsupported_value_type(self) -> None:
        self.assert_error({"when": object()}, "$.when has unsupported type object")
        self.assert_error({"items": [b"hunter2"]}, "$.items[0] has unsupported type bytes")

    def test_unsupported_value_under_sensitive_key(self) -> None:
        self.assert_error({"password": {1, 2}}, "$.password has unsupported type set")

    def test_non_finite_numbers(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assert_error({"v": value}, "$.v is not a finite number")

    def test_invalid_config(self) -> None:
        cases = (
            ({"placeholder": ""}, "placeholder must be a non-empty string"),
            ({"placeholder": "  "}, "placeholder must be a non-empty string"),
            ({"placeholder": 1}, "placeholder must be a non-empty string"),
            ({"extra_sensitive_keys": ["ssn"]}, "extra_sensitive_keys must be a tuple of strings"),
            ({"extra_sensitive_keys": ("--",)}, "extra_sensitive_keys entries must contain letters or digits"),
            ({"extra_sensitive_keys": (1,)}, "extra_sensitive_keys entries must contain letters or digits"),
            ({"max_depth": 0}, "max_depth must be a positive integer"),
            ({"max_depth": True}, "max_depth must be a positive integer"),
            ({"max_depth": 2.0}, "max_depth must be a positive integer"),
        )
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(LogRedactError) as ctx:
                    RedactionConfig(**kwargs)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)

    def test_errors_do_not_leak_values(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"password": "hunter2", "bad": float("nan")})
        self.assertNotIn("hunter2", str(ctx.exception))


class TestRedactRecords(unittest.TestCase):
    def test_batch_preserves_order(self) -> None:
        results = redact_records([{"msg": "a@example.com"}, {"msg": "ok"}])
        self.assertEqual([r.record["msg"] for r in results], [REDACTED, "ok"])
        self.assertEqual([r.redacted for r in results], [True, False])

    def test_empty_batch(self) -> None:
        self.assertEqual(redact_records([]), ())
        self.assertEqual(redact_records(iter(())), ())

    def test_batch_uses_config(self) -> None:
        results = redact_records([{"ssn": "1"}], RedactionConfig(extra_sensitive_keys=("ssn",)))
        self.assertEqual(results[0].record, {"ssn": REDACTED})

    def test_batch_error_names_index(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_records([{}, {"v": float("nan")}])
        self.assertEqual(str(ctx.exception), "records[1]: $.v is not a finite number")

    def test_invalid_batch_container(self) -> None:
        for records in ("abc", b"abc", {"a": 1}, 5):
            with self.subTest(records=records):
                with self.assertRaises(LogRedactError):
                    redact_records(records)  # type: ignore[arg-type]


class TestRedactJsonLine(unittest.TestCase):
    def test_round_trip_sorted_compact(self) -> None:
        line = json.dumps({"z": 1, "password": "hunter2", "msg": "hi a@example.com"})
        self.assertEqual(
            redact_json_line(line),
            '{"msg":"hi [REDACTED]","password":"[REDACTED]","z":1}',
        )

    def test_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"msg":"héllo"}'), '{"msg":"héllo"}')

    def test_surrounding_whitespace_allowed(self) -> None:
        self.assertEqual(redact_json_line('  {"a":1}\n'), '{"a":1}')

    def test_empty_line(self) -> None:
        for line in ("", "   ", "\n"):
            with self.subTest(line=line):
                with self.assertRaises(LogRedactError) as ctx:
                    redact_json_line(line)
                self.assertEqual(str(ctx.exception), "line is empty")

    def test_malformed_json_does_not_leak(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_json_line('{"password": "hunter2"')
        self.assertEqual(str(ctx.exception), "line is not valid JSON")
        self.assertIsNone(ctx.exception.__cause__)

    def test_non_object_json(self) -> None:
        for line in ("[1, 2]", '"text"', "null", "3"):
            with self.subTest(line=line):
                with self.assertRaises(LogRedactError) as ctx:
                    redact_json_line(line)
                self.assertEqual(str(ctx.exception), "record must be a JSON object")

    def test_non_finite_constants_rejected(self) -> None:
        for line in ('{"v": NaN}', '{"v": Infinity}', '{"v": -Infinity}'):
            with self.subTest(line=line):
                with self.assertRaises(LogRedactError) as ctx:
                    redact_json_line(line)
                self.assertEqual(str(ctx.exception), "line contains a non-finite number")

    def test_non_string_line(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line(b'{"a": 1}')  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
