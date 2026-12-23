import copy
import json
import unittest

from repo_ready.schema_mask_redactor_c23p1 import MAX_DEPTH, REDACTED, redact


def nested_lists(levels: int) -> list:
    data: list = []
    for _ in range(levels - 1):
        data = [data]
    return data


class TestKeyMatching(unittest.TestCase):
    def test_redacts_key_at_every_depth(self) -> None:
        data = {"password": "a", "nested": {"list": [{"password": "b", "id": 1}]}}
        self.assertEqual(
            redact(data, keys={"password"}),
            {"password": REDACTED, "nested": {"list": [{"password": REDACTED, "id": 1}]}},
        )

    def test_replaces_whole_value_of_any_type(self) -> None:
        for value in ({"a": 1}, [1, 2], "x", 0, 1.5, False, None):
            with self.subTest(value=value):
                self.assertEqual(redact({"secret": value}, keys=["secret"]), {"secret": REDACTED})

    def test_matching_is_exact_and_case_sensitive(self) -> None:
        data = {"Token": 1, "token_id": 2, "tok": 3}
        self.assertEqual(redact(data, keys=["token"]), data)

    def test_values_equal_to_a_key_name_are_kept(self) -> None:
        self.assertEqual(redact(["token", {"a": "token"}], keys=["token"]), ["token", {"a": "token"}])

    def test_dotted_key_name_is_matched_literally(self) -> None:
        self.assertEqual(redact({"a.b": 1}, keys=["a.b"]), {"a.b": REDACTED})


class TestPathMatching(unittest.TestCase):
    def test_path_is_anchored_at_the_root(self) -> None:
        data = {"user": {"email": "a"}, "admin": {"user": {"email": "b"}}, "email": "c"}
        self.assertEqual(
            redact(data, paths=["user.email"]),
            {"user": {"email": REDACTED}, "admin": {"user": {"email": "b"}}, "email": "c"},
        )

    def test_single_segment_path_matches_only_top_level(self) -> None:
        self.assertEqual(redact({"a": 1, "b": {"a": 2}}, paths=["a"]), {"a": REDACTED, "b": {"a": 2}})

    def test_lists_are_transparent(self) -> None:
        data = [{"users": [{"token": "a"}, [{"token": "b"}], 3]}]
        self.assertEqual(
            redact(data, paths=["users.token"]),
            [{"users": [{"token": REDACTED}, [{"token": REDACTED}], 3]}],
        )

    def test_list_index_is_not_a_segment(self) -> None:
        data = {"users": [{"token": "a"}]}
        self.assertEqual(redact(data, paths=["users.0.token"]), data)

    def test_path_does_not_match_a_literal_dotted_key(self) -> None:
        self.assertEqual(redact({"a.b": 1}, paths=["a.b"]), {"a.b": 1})

    def test_missing_path_changes_nothing(self) -> None:
        data = {"a": {"b": 1}}
        self.assertEqual(redact(data, paths=["a.c", "a.b.c", "z"]), data)

    def test_keys_and_paths_combine(self) -> None:
        data = {"password": 1, "db": {"host": "h", "port": 2}}
        self.assertEqual(
            redact(data, keys=["password"], paths=["db.host"]),
            {"password": REDACTED, "db": {"host": REDACTED, "port": 2}},
        )


class TestOutput(unittest.TestCase):
    def test_input_is_not_modified_or_shared(self) -> None:
        data = {"a": [{"token": "x"}], "b": {"c": []}}
        original = copy.deepcopy(data)
        result = redact(data, keys=["token"])
        self.assertEqual(data, original)
        self.assertIsNot(result["a"], data["a"])
        self.assertIsNot(result["b"]["c"], data["b"]["c"])

    def test_no_selectors_returns_equal_copy(self) -> None:
        data = {"a": [1, 2.5, True, None, "s"], "": {}}
        result = redact(data)
        self.assertEqual(result, data)
        self.assertIsNot(result, data)

    def test_scalar_documents_are_returned(self) -> None:
        for value in ("s", 1, 1.5, True, None):
            with self.subTest(value=value):
                self.assertEqual(redact(value, keys=["a"]), value)

    def test_custom_and_empty_mask(self) -> None:
        for mask in ("***", ""):
            with self.subTest(mask=mask):
                self.assertEqual(redact({"k": 1}, keys=["k"], mask=mask), {"k": mask})

    def test_order_is_preserved_regardless_of_selector_order(self) -> None:
        data = {"z": 1, "a": 2, "m": 3}
        first = redact(data, keys=["a", "z"])
        second = redact(data, keys=("z", "a", "a"))
        self.assertEqual(json.dumps(first), json.dumps(second))
        self.assertEqual(list(first), ["z", "a", "m"])

    def test_selectors_may_be_generators(self) -> None:
        result = redact({"a": 1, "b": 2}, keys=(k for k in ["a"]), paths=(p for p in ["b"]))
        self.assertEqual(result, {"a": REDACTED, "b": REDACTED})

    def test_shared_references_are_not_cycles(self) -> None:
        shared = {"token": 1}
        self.assertEqual(
            redact([shared, shared], keys=["token"]),
            [{"token": REDACTED}, {"token": REDACTED}],
        )


class TestInvalidInput(unittest.TestCase):
    def test_non_json_values_are_rejected(self) -> None:
        for value in ((1, 2), {1}, b"x", object()):
            with self.subTest(type=type(value).__name__), self.assertRaises(TypeError):
                redact({"a": [value]})

    def test_non_string_object_key_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact({"a": {1: "x"}})

    def test_non_finite_numbers_are_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                redact([value])

    def test_cycles_are_rejected(self) -> None:
        mapping: dict = {}
        mapping["self"] = mapping
        sequence: list = []
        sequence.append({"a": sequence})
        for data in (mapping, sequence):
            with self.subTest(type=type(data).__name__), self.assertRaisesRegex(ValueError, "circular"):
                redact(data)

    def test_depth_limit(self) -> None:
        self.assertEqual(redact(nested_lists(MAX_DEPTH)), nested_lists(MAX_DEPTH))
        with self.assertRaisesRegex(ValueError, "deeper"):
            redact(nested_lists(MAX_DEPTH + 1))

    def test_selectors_of_wrong_type_are_rejected(self) -> None:
        for name in ("keys", "paths"):
            for value in ("password", b"password", None, 1, [1], [None]):
                with self.subTest(name=name, value=value), self.assertRaises(TypeError):
                    redact({}, **{name: value})

    def test_empty_selectors_and_segments_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact({}, keys=[""])
        for path in ("", ".", ".a", "a.", "a..b"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                redact({}, paths=[path])

    def test_non_string_mask_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact({}, mask=None)

    def test_error_messages_do_not_leak_data(self) -> None:
        with self.assertRaises(TypeError) as caught:
            redact({"hunter2": b"hunter2"})
        self.assertNotIn("hunter2", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
