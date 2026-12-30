import copy
import dataclasses
import json
import unittest

from repo_ready.d30b_log_redact_178 import (
    DEFAULT_PLACEHOLDER,
    LogRedactError,
    RedactionPolicy,
    RedactionResult,
    redact_json_line,
    redact_json_lines,
    redact_record,
)

R = DEFAULT_PLACEHOLDER
# Secret-shaped values are assembled from parts so no full literal appears here.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
STRIPE_KEY = "sk" + "_live_" + "x9Y8" * 5
JWT_LIKE = "eyJ" + "hbGciOi" + "." + "abc" + "." + "def"


class TestHappyPath(unittest.TestCase):
    def test_sensitive_keys_replaced_whatever_type(self) -> None:
        record = {"password": "hunter2", "token": 12345, "secret": {"a": 1}, "msg": "ok"}
        result = redact_record(record)
        self.assertEqual(result.record, {"msg": "ok", "password": R, "secret": R, "token": R})
        self.assertEqual(result.redacted_paths, ("/password", "/secret", "/token"))
        self.assertTrue(result.redacted)

    def test_sensitive_key_matching_ignores_case_and_dashes(self) -> None:
        record = {"Authorization": "x", "API-KEY": "y", "Set-Cookie": "z", "tokens": "keep"}
        result = redact_record(record)
        self.assertEqual(result.record["Authorization"], R)
        self.assertEqual(result.record["API-KEY"], R)
        self.assertEqual(result.record["Set-Cookie"], R)
        self.assertEqual(result.record["tokens"], "keep")

    def test_bearer_token_in_text(self) -> None:
        record = {"msg": f"sent header bearer {JWT_LIKE}== ok"}
        self.assertEqual(redact_record(record).record["msg"], f"sent header bearer {R} ok")

    def test_api_key_formats(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, STRIPE_KEY):
            with self.subTest(key=key[:4]):
                result = redact_record({"msg": f"using {key} now"})
                self.assertEqual(result.record["msg"], f"using {R} now")

    def test_email_redacted(self) -> None:
        result = redact_record({"msg": "user alice.b+tag@mail.example.org logged in"})
        self.assertEqual(result.record["msg"], f"user {R} logged in")

    def test_credential_assignment(self) -> None:
        result = redact_record({"msg": "login password=hunter2&user=bob api_key: abc123, done"})
        self.assertEqual(result.record["msg"], f"login password={R}&user=bob api_key: {R}, done")

    def test_url_credentials(self) -> None:
        result = redact_record({"dsn": "postgres://admin:hunter2@db.local:5432/app"})
        self.assertEqual(result.record["dsn"], f"postgres://{R}@db.local:5432/app")

    def test_nested_structures_and_pointers(self) -> None:
        record = {
            "ctx": {"user": {"email": "bob@example.com", "id": 7}},
            "events": ["fine", "mail carol@example.com", {"passwd": "x"}],
            "a/b~c": "dave@example.com",
        }
        result = redact_record(record)
        self.assertEqual(
            result.redacted_paths,
            ("/a~1b~0c", "/ctx/user/email", "/events/1", "/events/2/passwd"),
        )
        self.assertEqual(result.record["ctx"]["user"], {"email": R, "id": 7})
        self.assertEqual(result.record["events"], ["fine", f"mail {R}", {"passwd": R}])

    def test_non_string_scalars_untouched(self) -> None:
        record = {"n": 1, "f": 1.5, "b": True, "z": None, "l": []}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.redacted_paths, ())
        self.assertFalse(result.redacted)

    def test_input_not_mutated(self) -> None:
        record = {"password": "hunter2", "nested": {"msg": "x@example.com"}}
        snapshot = copy.deepcopy(record)
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_custom_policy(self) -> None:
        policy = RedactionPolicy(sensitive_keys=("ssn",), placeholder="***")
        result = redact_record({"ssn": "123", "password": "hunter2", "m": "a@b.io"}, policy)
        self.assertEqual(result.record, {"m": "***", "password": "hunter2", "ssn": "***"})

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        self.assertIsInstance(result, RedactionResult)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.redacted_paths = ()  # type: ignore[misc]


class TestDeterminism(unittest.TestCase):
    def test_output_keys_sorted_regardless_of_input_order(self) -> None:
        a = redact_record({"b": "1", "a": {"d": "x", "c": "y"}})
        b = redact_record({"a": {"c": "y", "d": "x"}, "b": "1"})
        self.assertEqual(list(a.record), ["a", "b"])
        self.assertEqual(list(a.record["a"]), ["c", "d"])
        self.assertEqual(a, b)

    def test_idempotent(self) -> None:
        record = {
            "password": "hunter2",
            "msg": f"Bearer {JWT_LIKE} token={AWS_KEY} to ops@example.com",
            "dsn": "https://u:p@host/x",
        }
        once = redact_record(record)
        twice = redact_record(once.record)
        self.assertEqual(twice.record, once.record)
        self.assertEqual(twice.redacted_paths, ())

    def test_line_output_is_canonical(self) -> None:
        line = '{"z": 1, "msg": "hi bob@example.com", "a": [1, 2]}'
        self.assertEqual(redact_json_line(line), f'{{"a":[1,2],"msg":"hi {R}","z":1}}')
        self.assertEqual(redact_json_line(line), redact_json_line(redact_json_line(line)))


class TestEdgeCases(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))

    def test_empty_string_value(self) -> None:
        self.assertEqual(redact_record({"msg": ""}).record, {"msg": ""})

    def test_placeholder_value_not_reported(self) -> None:
        self.assertEqual(redact_record({"password": R}).redacted_paths, ())

    def test_lookalikes_not_redacted(self) -> None:
        msg = "AKIA123 short, user@localhost, bearer, sk_live_short, token count 4"
        self.assertEqual(redact_record({"msg": msg}).record["msg"], msg)

    def test_max_depth_boundary(self) -> None:
        policy = RedactionPolicy(max_depth=3)
        redact_record({"a": {"b": {}}}, policy)
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": {"c": {}}}}, policy)
        with self.assertRaises(LogRedactError):
            redact_record({"a": [[[]]]}, policy)

    def test_depth_one_allows_flat_record_only(self) -> None:
        policy = RedactionPolicy(max_depth=1)
        self.assertEqual(redact_record({"a": 1}, policy).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, policy)

    def test_sensitive_container_still_validated(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"password": {"x": float("nan")}})

    def test_json_lines(self) -> None:
        lines = ['{"m":"a@b.io"}', '{"password":"hunter2"}', "{}"]
        self.assertEqual(redact_json_lines(lines), [f'{{"m":"{R}"}}', f'{{"password":"{R}"}}', "{}"])
        self.assertEqual(redact_json_lines([]), [])

    def test_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"m":"héllo"}'), '{"m":"héllo"}')


class TestInvalidRecords(unittest.TestCase):
    def assert_rejected(self, record: object) -> None:
        with self.assertRaises(LogRedactError):
            redact_record(record)  # type: ignore[arg-type]

    def test_non_dict_records(self) -> None:
        for record in (None, [], "{}", 1, ({"a": 1},)):
            with self.subTest(record=record):
                self.assert_rejected(record)

    def test_non_string_keys(self) -> None:
        self.assert_rejected({1: "x"})
        self.assert_rejected({"a": {None: "x"}})

    def test_unsupported_values(self) -> None:
        for value in ((1, 2), {1, 2}, b"x", object(), float("inf"), float("-inf"), float("nan")):
            with self.subTest(value=repr(value)):
                self.assert_rejected({"a": value})
                self.assert_rejected({"a": [value]})

    def test_error_does_not_leak_contents(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"password": "hunter2", "x": (1,)})
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)


class TestInvalidLines(unittest.TestCase):
    def assert_rejected(self, line: object) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line(line)  # type: ignore[arg-type]

    def test_malformed_lines(self) -> None:
        cases = [
            "",
            "   ",
            "{",
            "not json",
            "[]",
            '"str"',
            "1",
            "null",
            '{"a":1}\n',
            '{"a":\n1}',
            '{"a":1}\r',
            '{"a":1}{"b":2}',
            '{"a":NaN}',
            '{"a":Infinity}',
            '{"a":-Infinity}',
            '{"a":1,"a":2}',
            '{"o":{"k":1,"k":1}}',
            "[" * 5000 + "]" * 5000,
            None,
            b'{"a":1}',
        ]
        for line in cases:
            with self.subTest(line=repr(line)[:40]):
                self.assert_rejected(line)

    def test_line_depth_limit(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a":{"b":{}}}', RedactionPolicy(max_depth=2))

    def test_lines_must_be_list(self) -> None:
        for lines in ("{}", ("{}",), None):
            with self.subTest(lines=lines):
                with self.assertRaises(LogRedactError):
                    redact_json_lines(lines)  # type: ignore[arg-type]

    def test_lines_error_names_line_number(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_json_lines(["{}", "{bad"])
        self.assertTrue(str(ctx.exception).startswith("line 2: "))


class TestInvalidPolicy(unittest.TestCase):
    def test_sensitive_keys_validation(self) -> None:
        for keys in ("password", ["password"], (1,), ("",), ("  ",), ("pass word",), ("a.b",), ("password\n",), (" token",)):
            with self.subTest(keys=keys):
                with self.assertRaises(LogRedactError):
                    RedactionPolicy(sensitive_keys=keys)  # type: ignore[arg-type]

    def test_empty_sensitive_keys_allowed(self) -> None:
        result = redact_record({"password": "hunter2"}, RedactionPolicy(sensitive_keys=()))
        self.assertEqual(result.record, {"password": "hunter2"})

    def test_placeholder_validation(self) -> None:
        for placeholder in ("", "   ", None, 1, "a\nb", "x@example.com", "Bearer abc"):
            with self.subTest(placeholder=placeholder):
                with self.assertRaises(LogRedactError):
                    RedactionPolicy(placeholder=placeholder)  # type: ignore[arg-type]

    def test_max_depth_validation(self) -> None:
        for depth in (0, -1, 1001, True, 2.0, "3", None):
            with self.subTest(depth=depth):
                with self.assertRaises(LogRedactError):
                    RedactionPolicy(max_depth=depth)  # type: ignore[arg-type]
        self.assertEqual(RedactionPolicy(max_depth=1000).max_depth, 1000)

    def test_policy_equality(self) -> None:
        self.assertEqual(RedactionPolicy(), RedactionPolicy())
        self.assertEqual(json.loads(redact_json_line("{}", RedactionPolicy())), {})


if __name__ == "__main__":
    unittest.main()
