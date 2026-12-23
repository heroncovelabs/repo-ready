import copy
import itertools
import json
import unittest

from repo_ready.json_flatten_dot_codec_a23p2_d23m2_083 import (
    KeyCollisionError,
    flatten,
    unflatten,
)


class TestFlatten(unittest.TestCase):
    def test_nested_dicts_and_lists_in_document_order(self) -> None:
        value = {"b": {"c": 1, "d": [True, None]}, "a": [{"e": "x"}], "f": 2.5}

        self.assertEqual(
            list(flatten(value).items()),
            [("b.c", 1), ("b.d.0", True), ("b.d.1", None), ("a.0.e", "x"), ("f", 2.5)],
        )

    def test_root_list(self) -> None:
        self.assertEqual(flatten([1, [2]]), {"0": 1, "1.0": 2})

    def test_empty_containers(self) -> None:
        self.assertEqual(flatten({}), {})
        self.assertEqual(flatten([]), {"\\": []})
        self.assertEqual(flatten({"a": {}, "b": []}), {"a": {}, "b": []})

    def test_special_keys_are_escaped(self) -> None:
        self.assertEqual(flatten({"a.b": 1}), {"a\\.b": 1})
        self.assertEqual(flatten({"a\\b": 1}), {"a\\\\b": 1})
        self.assertEqual(flatten({"a": {"0": 1}}), {"a.\\0": 1})
        self.assertEqual(flatten({"01": 1, "-1": 2}), {"01": 1, "-1": 2})
        self.assertEqual(flatten({"": {"": 1}}), {".": 1})

    def test_input_is_not_modified_and_empties_are_copied(self) -> None:
        value = {"a": [], "b": [{"c": {}}]}
        original = copy.deepcopy(value)

        flat = flatten(value)
        flat["a"].append(1)

        self.assertEqual(value, original)

    def test_shared_references_are_allowed(self) -> None:
        shared = [1]

        self.assertEqual(flatten([shared, shared]), {"0.0": 1, "1.0": 1})

    def test_circular_reference(self) -> None:
        value: list = []
        value.append({"a": value})

        with self.assertRaises(ValueError):
            flatten(value)

    def test_invalid_types(self) -> None:
        for value in (1, "x", None, (1,), {1: 2}, {"a": (1,)}, {"a": {1, 2}}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                flatten(value)

    def test_non_finite_numbers(self) -> None:
        for number in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(number=number), self.assertRaises(ValueError):
                flatten([number])


class TestRoundTrip(unittest.TestCase):
    def assert_round_trip(self, value: dict | list) -> None:
        restored = unflatten(flatten(value))
        # Serialised form distinguishes True/1/1.0 and checks key order.
        self.assertEqual(json.dumps(restored), json.dumps(value))

    def test_tricky_documents(self) -> None:
        for value in (
            {},
            [],
            [[]],
            [{}],
            {"": []},
            {"\\": []},
            {"0": "dict, not list"},
            {"\\0": 1, "0": 2, "\\\\0": 3},
            {"a.b": 1, "a": {"b": 2}},
            {"a\\": {"b": 1}, "a\\.b": 2},
            {"": 1, ".": 2, "..": {"": {"": 3}}},
            {"line\nbreak": {"é.\U0001f600": [False, 0, 0.0, -0.0, ""]}},
            {"big": 10**30, "list": list(range(12))},
        ):
            with self.subTest(value=value):
                self.assert_round_trip(value)

    def test_every_pair_of_adversarial_keys(self) -> None:
        keys = ["", ".", "\\", "0", "1", "00", "\\0", "a", "a.", ".a", "a\\.", "0.0"]
        for outer, inner in itertools.product(keys, repeat=2):
            with self.subTest(outer=outer, inner=inner):
                self.assert_round_trip({outer: {inner: 1}, inner + "x": [outer]})
                self.assert_round_trip({outer: 1, inner: [2]})

    def test_deep_nesting_does_not_recurse(self) -> None:
        value: list = [1]
        for _ in range(5000):
            value = [value]

        flat = flatten(value)
        node = unflatten(flat)

        self.assertEqual(list(flat), [".".join("0" * 5001)])
        for _ in range(5000):
            self.assertEqual(len(node), 1)
            node = node[0]
        self.assertEqual(node, [1])


class TestUnflatten(unittest.TestCase):
    def test_indices_in_any_order(self) -> None:
        flat = {f"a.{i}": i for i in reversed(range(11))}

        self.assertEqual(unflatten(flat), {"a": list(range(11))})

    def test_collisions_are_rejected_in_either_order(self) -> None:
        cases = (
            {"a": 1, "a.b": 2},
            {"a": {}, "a.b": 2},
            {"a": [], "a.0": 2},
            {"a": None, "a.b.c": 2},
            {"a.0": 1, "a.b": 2},
            {"a.0": 1, "a.\\0": 2},
            {"0": 1, "a": 2},
            {"\\": [], "0": 1},
        )
        for case in cases:
            for items in (list(case.items()), list(case.items())[::-1]):
                with self.subTest(items=items), self.assertRaises(KeyCollisionError):
                    unflatten(dict(items))

    def test_collision_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(KeyCollisionError, ValueError))

    def test_index_gaps_are_rejected(self) -> None:
        for flat in ({"1": "x"}, {"a.0": 1, "a.2": 2}, {"999999999999": 1}):
            with self.subTest(flat=flat), self.assertRaises(ValueError):
                unflatten(flat)

    def test_non_canonical_escapes_are_rejected(self) -> None:
        for key in ("a\\", "\\a", "a\\0", "\\00", "\\0a", "a.\\", "\\\n"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                unflatten({key: 1})

    def test_invalid_values(self) -> None:
        for flat in ({"a": {"b": 1}}, {"a": [1]}, {"a": float("nan")}, {"\\": 1}, {"\\": {}}):
            with self.subTest(flat=flat), self.assertRaises(ValueError):
                unflatten(flat)

    def test_invalid_types(self) -> None:
        for flat in ([], "a", {1: 2}, {"a": (1,)}):
            with self.subTest(flat=flat), self.assertRaises(TypeError):
                unflatten(flat)

    def test_input_is_not_modified_and_empties_are_copied(self) -> None:
        flat = {"a": [], "b.c": {}}

        result = unflatten(flat)
        result["a"].append(1)
        result["b"]["c"]["d"] = 1

        self.assertEqual(flat, {"a": [], "b.c": {}})


if __name__ == "__main__":
    unittest.main()
