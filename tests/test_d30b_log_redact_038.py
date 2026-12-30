import dataclasses
import json
import unittest

from repo_ready.d30b_log_redact_038 import (
    DEFAULT_MASK,
    MAX_DEPTH_LIMIT,
    LogRedactError,
    Redaction,
    RedactionPolicy,
    RedactionResult,
    redact_json_line,
    redact_record,
)

# Credential-shaped values are assembled from parts so no full literal lives in the source.
BEARER_TOKEN = "eyJ" + "abc123" * 4 + ".sig"
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
STRIPE_KEY = "sk_" + "live_" + "Z9y8" * 5


def nested(depth: int) -> dict:
    record: dict = {}
    for _ in range(depth - 1):
        record = {"n": record}
    return record


class TestKeyRedaction(unittest.TestCase):
    def test_sensitive_keys_replaced_whatever_the_value_type(self) -> None:
        result = redact_record({"password": "hunter2", "token": 42, "secret": {"a": [1]}, "user": "bob"})
        self.assertEqual(
            result.record,
            {"password": DEFAULT_MASK, "secret": DEFAULT_MASK, "token": DEFAULT_MASK, "user": "bob"},
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction(("password",), "key", 1),
                Redaction(("secret",), "key", 1),
                Redaction(("token",), "key", 1),
            ),
        )

    def test_key_match_ignores_case_and_dashes(self) -> None:
        result = redact_record({"API-Key": "hunter2", "Authorization": "x", "Set-Cookie": "y"})
        self.assertEqual(set(result.record.values()), {DEFAULT_MASK})
        self.assertEqual(len(result.redactions), 3)

    def test_nested_paths_include_list_indices(self) -> None:
        result = redact_record({"req": {"headers": [{"cookie": "c"}, {"accept": "*/*"}]}})
        self.assertEqual(result.record["req"]["headers"], [{"cookie": DEFAULT_MASK}, {"accept": "*/*"}])
        self.assertEqual(result.redactions, (Redaction(("req", "headers", 0, "cookie"), "key", 1),))

    def test_custom_policy(self) -> None:
        policy = RedactionPolicy(mask="***", sensitive_keys=("Session-ID", "session_id"))
        self.assertEqual(policy.sensitive_keys, ("session_id",))
        result = redact_record({"session-id": "abc", "password": "hunter2"}, policy)
        self.assertEqual(result.record, {"password": "hunter2", "session-id": "***"})

    def test_empty_sensitive_keys_disables_key_rule(self) -> None:
        result = redact_record({"password": "hunter2"}, RedactionPolicy(sensitive_keys=()))
        self.assertFalse(result.changed)


class TestTextRedaction(unittest.TestCase):
    def redact(self, text: str) -> RedactionResult:
        return redact_record({"msg": text})

    def test_bearer_token(self) -> None:
        result = self.redact(f"auth header bearer {BEARER_TOKEN} ok")
        self.assertEqual(result.record["msg"], f"auth header bearer {DEFAULT_MASK} ok")
        self.assertEqual(result.redactions, (Redaction(("msg",), "bearer", 1),))

    def test_api_key_formats(self) -> None:
        result = self.redact(f"keys {AWS_KEY}, {GITHUB_TOKEN}; {STRIPE_KEY}")
        self.assertEqual(result.record["msg"], f"keys {DEFAULT_MASK}, {DEFAULT_MASK}; {DEFAULT_MASK}")
        self.assertEqual(result.redactions, (Redaction(("msg",), "api_key", 3),))

    def test_api_key_needs_exact_shape(self) -> None:
        self.assertFalse(self.redact("AKIA" + "ABCD" * 3).changed)
        self.assertFalse(self.redact("x" + AWS_KEY).changed)

    def test_credential_assignment_keeps_name(self) -> None:
        result = self.redact("login password=hunter2&pwd: hunter3 api-key=abc")
        self.assertEqual(
            result.record["msg"],
            f"login password={DEFAULT_MASK}&pwd: {DEFAULT_MASK} api-key={DEFAULT_MASK}",
        )
        self.assertEqual(result.redactions, (Redaction(("msg",), "credential", 3),))

    def test_email(self) -> None:
        result = self.redact("from alice.smith+logs@mail.example.co.uk to bob@example.com")
        self.assertEqual(result.record["msg"], f"from {DEFAULT_MASK} to {DEFAULT_MASK}")
        self.assertEqual(result.redactions, (Redaction(("msg",), "email", 2),))

    def test_url_credentials_before_email(self) -> None:
        result = self.redact("dsn postgres://admin:hunter2@db.example.com/app")
        self.assertEqual(result.record["msg"], f"dsn postgres://{DEFAULT_MASK}@db.example.com/app")
        self.assertEqual(result.redactions, (Redaction(("msg",), "url_credential", 1),))

    def test_multiple_kinds_reported_in_rule_order(self) -> None:
        result = self.redact(f"bob@example.com token={BEARER_TOKEN} Bearer {BEARER_TOKEN}")
        self.assertEqual([r.kind for r in result.redactions], ["bearer", "credential", "email"])

    def test_plain_text_untouched(self) -> None:
        for text in ("", "user logged in", "a @ b", "token", "email: none", "Bearer"):
            with self.subTest(text=text):
                result = self.redact(text)
                self.assertEqual(result.record, {"msg": text})
                self.assertFalse(result.changed)

    def test_non_string_scalars_untouched(self) -> None:
        record = {"n": 0, "f": -1.5, "b": True, "z": None, "big": 2**80}
        self.assertEqual(redact_record(record), RedactionResult(record, ()))


class TestDeterminism(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))

    def test_output_keys_sorted_and_input_not_mutated(self) -> None:
        record = {"z": "bob@example.com", "a": {"y": 1, "b": [2]}, "password": "hunter2"}
        snapshot = json.loads(json.dumps(record))
        result = redact_record(record)
        self.assertEqual(list(result.record), ["a", "password", "z"])
        self.assertEqual(list(result.record["a"]), ["b", "y"])
        self.assertEqual(record, snapshot)
        self.assertEqual([r.path for r in result.redactions], [("password",), ("z",)])

    def test_insertion_order_does_not_matter(self) -> None:
        a = redact_record({"x": "a@example.com", "y": "secret=1"})
        b = redact_record({"y": "secret=1", "x": "a@example.com"})
        self.assertEqual(a, b)
        self.assertEqual(json.dumps(a.record), json.dumps(b.record))

    def test_idempotent(self) -> None:
        record = {"password": "hunter2", "msg": f"Bearer {BEARER_TOKEN} token=x a@example.com"}
        first = redact_record(record)
        second = redact_record(first.record)
        self.assertEqual(second.record, first.record)
        self.assertEqual(second.redactions, ())

    def test_idempotent_with_alphanumeric_mask(self) -> None:
        policy = RedactionPolicy(mask="XXXX")
        first = redact_record({"msg": f"Bearer {BEARER_TOKEN} token=hunter2"}, policy)
        self.assertEqual(redact_record(first.record, policy).redactions, ())

    def test_results_are_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.redactions = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            RedactionPolicy().mask = "x"  # type: ignore[misc]


class TestDepth(unittest.TestCase):
    def test_depth_boundaries(self) -> None:
        policy = RedactionPolicy(max_depth=3)
        self.assertEqual(redact_record(nested(3), policy).record, nested(3))
        with self.assertRaisesRegex(LogRedactError, r"exceeds max_depth 3"):
            redact_record(nested(4), policy)

    def test_lists_count_towards_depth(self) -> None:
        policy = RedactionPolicy(max_depth=2)
        self.assertEqual(redact_record({"a": [1, "x"]}, policy).record, {"a": [1, "x"]})
        with self.assertRaises(LogRedactError):
            redact_record({"a": [[1]]}, policy)

    def test_depth_one_allows_only_flat_records(self) -> None:
        policy = RedactionPolicy(max_depth=1)
        self.assertEqual(redact_record({"a": 1}, policy).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {}}, policy)

    def test_depth_applies_under_sensitive_keys(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"password": {"a": {}}}, RedactionPolicy(max_depth=2))

    def test_max_limit_accepted(self) -> None:
        policy = RedactionPolicy(max_depth=MAX_DEPTH_LIMIT)
        self.assertEqual(redact_record(nested(MAX_DEPTH_LIMIT), policy).record, nested(MAX_DEPTH_LIMIT))


class TestRecordErrors(unittest.TestCase):
    def test_record_must_be_dict(self) -> None:
        for bad in (None, [], "{}", 1, (("a", 1),)):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "record must be a dict"):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_keys(self) -> None:
        with self.assertRaisesRegex(LogRedactError, r"record\['a'\] has a non-string key"):
            redact_record({"a": {1: "x"}})  # type: ignore[dict-item]

    def test_unsupported_values(self) -> None:
        for bad in ((1, 2), {1}, b"x", object(), 1j):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "unsupported type"):
                redact_record({"a": [bad]})

    def test_non_finite_floats(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, r"record\['x'\]\[0\]"):
                redact_record({"x": [bad]})

    def test_error_does_not_leak_values(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"password": "hunter2", "bad": b"hunter2"})
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_policy_type_checked(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "policy must be a RedactionPolicy"):
            redact_record({}, {"mask": "x"})  # type: ignore[arg-type]

    def test_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


class TestPolicyValidation(unittest.TestCase):
    def test_invalid_masks(self) -> None:
        for bad in ("", " ", "a b", "x@y", "x\n", "\t", "é", "x" * 65, None, 1):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "mask"):
                RedactionPolicy(mask=bad)  # type: ignore[arg-type]

    def test_mask_length_boundary(self) -> None:
        self.assertEqual(RedactionPolicy(mask="x" * 64).mask, "x" * 64)
        self.assertEqual(RedactionPolicy(mask="*").mask, "*")

    def test_invalid_sensitive_keys(self) -> None:
        for bad in (["password"], "password", ("",), ("a b",), ("key\n",), ("k" * 65,), (1,), ("ok", None)):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "sensitive_keys"):
                RedactionPolicy(sensitive_keys=bad)  # type: ignore[arg-type]

    def test_invalid_max_depth(self) -> None:
        for bad in (0, -1, MAX_DEPTH_LIMIT + 1, True, 1.0, "3", None):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "max_depth"):
                RedactionPolicy(max_depth=bad)  # type: ignore[arg-type]


class TestJsonLine(unittest.TestCase):
    def test_canonical_output(self) -> None:
        line = json.dumps({"msg": "mail bob@example.com", "level": "info", "password": "hunter2"})
        self.assertEqual(
            redact_json_line(line),
            '{"level":"info","msg":"mail [REDACTED]","password":"[REDACTED]"}',
        )

    def test_empty_object_and_unicode(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")
        self.assertEqual(redact_json_line('{"m":"caf\\u00e9"}'), '{"m":"café"}')

    def test_custom_policy(self) -> None:
        self.assertEqual(redact_json_line('{"token":"t"}', RedactionPolicy(mask="<x>")), '{"token":"<x>"}')

    def test_rejects_bad_framing(self) -> None:
        for bad in ("", " ", '{"a":1}\n', ' {"a":1}', '{"a":1} ', '{"a":\n1}', '{"a":1}\r'):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "single non-empty"):
                redact_json_line(bad)

    def test_rejects_invalid_json(self) -> None:
        for bad in ("{", '{"a":1}{}', "{'a':1}", '{"a":1,}', "nope"):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "not valid JSON"):
                redact_json_line(bad)

    def test_rejects_non_objects(self) -> None:
        for bad in ("[]", "1", '"s"', "null", "true"):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "JSON object"):
                redact_json_line(bad)

    def test_rejects_duplicate_keys(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "duplicate"):
            redact_json_line('{"password":"hunter2","password":"x"}')

    def test_rejects_non_finite_numbers(self) -> None:
        for bad in ('{"a":NaN}', '{"a":Infinity}', '{"a":[-Infinity]}'):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "non-finite"):
                redact_json_line(bad)

    def test_rejects_too_deep(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "max_depth"):
            redact_json_line('{"a":{"b":{}}}', RedactionPolicy(max_depth=2))

    def test_rejects_extremely_deep_input(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a":' * 100_000 + "1" + "}" * 100_000)

    def test_rejects_non_string(self) -> None:
        for bad in (b"{}", None, {}):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "line must be a string"):
                redact_json_line(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
