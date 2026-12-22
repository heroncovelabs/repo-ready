import math
import unittest

from repo_ready.schema_mask_redactor import REDACTED, redact_fields


class TestKeyRedaction(unittest.TestCase):
    def test_redacts_key_at_root(self) -> None:
        self.assertEqual(redact_fields({"password": "x", "name": "ana"}, keys=["password"]), {"password": REDACTED, "name": "ana"})

    def test_redacts_key_at_any_depth(self) -> None:
        data = {"db": {"password": "x", "host": "h"}, "cache": {"nested": {"password": "y"}}}
        self.assertEqual(
            redact_fields(data, keys=["password"]),
            {"db": {"password": REDACTED, "host": "h"}, "cache": {"nested": {"password": REDACTED}}},
        )

    def test_redacts_key_inside_list_elements(self) -> None:
        data = {"users": [{"token": "a", "id": 1}, {"token": "b", "id": 2}]}
        self.assertEqual(
            redact_fields(data, keys=["token"]),
            {"users": [{"token": REDACTED, "id": 1}, {"token": REDACTED, "id": 2}]},
        )

    def test_redacts_key_inside_nested_lists(self) -> None:
        data = [[{"secret": 1}], [[{"secret": 2}]]]
        self.assertEqual(redact_fields(data, keys=["secret"]), [[{"secret": REDACTED}], [[{"secret": REDACTED}]]])

    def test_key_names_are_exact_and_case_sensitive(self) -> None:
        data = {"password": 1, "Password": 2, "passwords": 3, "my_password": 4}
        self.assertEqual(
            redact_fields(data, keys=["password"]),
            {"password": REDACTED, "Password": 2, "passwords": 3, "my_password": 4},
        )

    def test_dotted_key_name_is_literal_not_a_path(self) -> None:
        data = {"db.password": "x", "db": {"password": "y"}}
        self.assertEqual(
            redact_fields(data, keys=["db.password"]),
            {"db.password": REDACTED, "db": {"password": "y"}},
        )

    def test_redacts_non_string_values_of_any_type(self) -> None:
        data = {"a": {"k": [1, 2]}, "b": {"k": {"x": 1}}, "c": {"k": None}, "d": {"k": False}}
        self.assertEqual(
            redact_fields(data, keys=["k"]),
            {"a": {"k": REDACTED}, "b": {"k": REDACTED}, "c": {"k": REDACTED}, "d": {"k": REDACTED}},
        )

    def test_multiple_keys(self) -> None:
        data = {"a": 1, "b": 2, "c": 3}
        self.assertEqual(redact_fields(data, keys=("a", "c")), {"a": REDACTED, "b": 2, "c": REDACTED})

    def test_keys_accepts_any_iterable(self) -> None:
        data = {"a": 1, "b": 2}
        self.assertEqual(redact_fields(data, keys=iter(["b"])), {"a": 1, "b": REDACTED})
        self.assertEqual(redact_fields(data, keys={"a"}), {"a": REDACTED, "b": 2})

    def test_redacted_value_is_not_traversed(self) -> None:
        data = {"outer": {"password": {"password": "inner"}}}
        self.assertEqual(redact_fields(data, keys=["password"]), {"outer": {"password": REDACTED}})


class TestPathRedaction(unittest.TestCase):
    def test_redacts_root_anchored_path(self) -> None:
        data = {"db": {"password": "x", "host": "h"}}
        self.assertEqual(redact_fields(data, paths=["db.password"]), {"db": {"password": REDACTED, "host": "h"}})

    def test_path_does_not_match_elsewhere(self) -> None:
        data = {"other": {"db": {"password": "x"}}, "password": "y"}
        self.assertEqual(redact_fields(data, paths=["db.password"]), data)

    def test_path_does_not_match_partial_prefix(self) -> None:
        data = {"db": {"password": "x"}}
        self.assertEqual(redact_fields(data, paths=["password"]), data)
        self.assertEqual(redact_fields(data, paths=["db.password.extra"]), data)

    def test_path_redacts_whole_subtree(self) -> None:
        data = {"auth": {"creds": {"user": "u", "pass": "p"}, "id": 1}}
        self.assertEqual(redact_fields(data, paths=["auth.creds"]), {"auth": {"creds": REDACTED, "id": 1}})

    def test_path_traverses_lists_transparently(self) -> None:
        data = {"users": [{"token": "a", "name": "x"}, {"token": "b", "name": "y"}]}
        self.assertEqual(
            redact_fields(data, paths=["users.token"]),
            {"users": [{"token": REDACTED, "name": "x"}, {"token": REDACTED, "name": "y"}]},
        )

    def test_path_through_nested_lists(self) -> None:
        data = {"a": [[{"b": [{"c": 1}]}]]}
        self.assertEqual(redact_fields(data, paths=["a.b.c"]), {"a": [[{"b": [{"c": REDACTED}]}]]})

    def test_path_into_list_value_redacts_whole_list(self) -> None:
        data = {"db": {"ids": [1, 2]}}
        self.assertEqual(redact_fields(data, paths=["db.ids"]), {"db": {"ids": REDACTED}})

    def test_path_on_scalar_is_ignored(self) -> None:
        data = {"db": "plain"}
        self.assertEqual(redact_fields(data, paths=["db.password"]), data)

    def test_top_level_list_with_path(self) -> None:
        data = [{"x": {"y": 1}}, {"x": {"y": 2}, "z": 3}]
        self.assertEqual(redact_fields(data, paths=["x.y"]), [{"x": {"y": REDACTED}}, {"x": {"y": REDACTED}, "z": 3}])

    def test_multiple_paths_combine(self) -> None:
        data = {"a": {"b": 1, "c": 2}, "d": 3}
        self.assertEqual(redact_fields(data, paths=["a.b", "d"]), {"a": {"b": REDACTED, "c": 2}, "d": REDACTED})

    def test_paths_and_keys_combine(self) -> None:
        data = {"token": 1, "a": {"token": 2, "b": {"secret": 3, "keep": 4}}}
        self.assertEqual(
            redact_fields(data, keys=["token"], paths=["a.b.secret"]),
            {"token": REDACTED, "a": {"token": REDACTED, "b": {"secret": REDACTED, "keep": 4}}},
        )

    def test_paths_and_keys_may_overlap(self) -> None:
        data = {"a": {"password": 1}}
        self.assertEqual(redact_fields(data, keys=["password"], paths=["a.password"]), {"a": {"password": REDACTED}})


class TestOutputShape(unittest.TestCase):
    def test_no_rules_returns_equal_copy(self) -> None:
        data = {"a": [1, {"b": None}], "c": "d"}
        result = redact_fields(data)
        self.assertEqual(result, data)
        self.assertIsNot(result, data)

    def test_input_is_not_mutated(self) -> None:
        data = {"password": "x", "nested": {"password": "y", "items": [{"password": "z"}]}}
        snapshot = {"password": "x", "nested": {"password": "y", "items": [{"password": "z"}]}}
        redact_fields(data, keys=["password"], paths=["nested.items.password"])
        self.assertEqual(data, snapshot)

    def test_result_containers_are_fresh_objects(self) -> None:
        inner = {"keep": [1]}
        result = redact_fields({"a": inner}, keys=["other"])
        self.assertEqual(result, {"a": {"keep": [1]}})
        self.assertIsNot(result["a"], inner)
        self.assertIsNot(result["a"]["keep"], inner["keep"])

    def test_preserves_member_order(self) -> None:
        data = {"z": 1, "password": 2, "a": 3, "m": {"b": 4, "password": 5}}
        result = redact_fields(data, keys=["password"])
        self.assertEqual(list(result), ["z", "password", "a", "m"])
        self.assertEqual(list(result["m"]), ["b", "password"])

    def test_scalars_pass_through(self) -> None:
        self.assertIsNone(redact_fields(None))
        self.assertIs(redact_fields(True), True)
        self.assertEqual(redact_fields(7, keys=["a"]), 7)
        self.assertEqual(redact_fields("text", paths=["a.b"]), "text")
        self.assertEqual(redact_fields(1.5), 1.5)

    def test_empty_containers(self) -> None:
        self.assertEqual(redact_fields({}, keys=["a"]), {})
        self.assertEqual(redact_fields([], paths=["a.b"]), [])
        self.assertEqual(redact_fields({"a": {}}, keys=["a"]), {"a": REDACTED})

    def test_tuples_become_lists(self) -> None:
        self.assertEqual(redact_fields({"a": (1, {"k": 2})}, keys=["k"]), {"a": [1, {"k": REDACTED}]})

    def test_shared_subobjects_are_allowed(self) -> None:
        shared = {"password": "x"}
        result = redact_fields({"one": shared, "two": [shared]}, keys=["password"])
        self.assertEqual(result, {"one": {"password": REDACTED}, "two": [{"password": REDACTED}]})

    def test_is_deterministic(self) -> None:
        data = {"b": [{"token": 1}], "a": {"token": 2, "x": {"token": 3}}}
        first = redact_fields(data, keys=["token"], paths=["a.x"])
        for _ in range(3):
            self.assertEqual(redact_fields(data, keys=["token"], paths=["a.x"]), first)


class TestEmptyRules(unittest.TestCase):
    def test_empty_keys_and_paths_redact_nothing(self) -> None:
        data = {"password": "x"}
        self.assertEqual(redact_fields(data, keys=[], paths=()), data)

    def test_generator_inputs_are_consumed_once(self) -> None:
        data = {"a": 1, "b": {"c": 2}}
        self.assertEqual(redact_fields(data, keys=(k for k in ["a"]), paths=(p for p in ["b.c"])), {"a": REDACTED, "b": {"c": REDACTED}})


class TestInvalidKeys(unittest.TestCase):
    def test_single_string_keys_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({"a": 1}, keys="a")

    def test_single_string_paths_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({"a": 1}, paths="a")

    def test_non_string_key_name_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({"a": 1}, keys=[1])  # type: ignore[list-item]

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({"a": 1}, paths=[None])  # type: ignore[list-item]

    def test_empty_key_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_fields({"": 1}, keys=[""])

    def test_malformed_paths_rejected(self) -> None:
        for path in ["", ".", "a.", ".a", "a..b", "..", "a."]:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    redact_fields({"a": 1}, paths=[path])

    def test_validation_happens_even_without_matching_data(self) -> None:
        with self.assertRaises(ValueError):
            redact_fields(None, paths=["a..b"])


class TestInvalidValues(unittest.TestCase):
    def test_unsupported_value_type_rejected(self) -> None:
        for bad in [object(), {1, 2}, b"bytes", bytearray(b"x")]:
            with self.subTest(value=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_fields({"a": bad})

    def test_unsupported_top_level_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields(object())

    def test_non_string_object_member_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({1: "x"})

    def test_non_string_member_rejected_in_nested_object(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({"a": [{None: 1}]})

    def test_non_finite_floats_rejected(self) -> None:
        for bad in [math.nan, math.inf, -math.inf]:
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    redact_fields({"a": bad})

    def test_cyclic_dict_rejected(self) -> None:
        data: dict[str, object] = {"a": 1}
        data["self"] = data
        with self.assertRaises(ValueError):
            redact_fields(data, keys=["a"])

    def test_cyclic_list_rejected(self) -> None:
        data: list[object] = [1]
        data.append(data)
        with self.assertRaises(ValueError):
            redact_fields(data)


if __name__ == "__main__":
    unittest.main()
