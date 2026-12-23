import json
import unittest

from repo_ready.json_flatten_dot_codec_n23p1 import flatten, unflatten


class TestFlatten(unittest.TestCase):
    def test_nested_dicts_and_lists(self) -> None:
        document = {"a": {"b": 1, "c": [True, None, {"d": "x"}]}, "e": 2.5}

        self.assertEqual(
            flatten(document),
            {"a.b": 1, "a.c.0": True, "a.c.1": None, "a.c.2.d": "x", "e": 2.5},
        )

    def test_empty_document(self) -> None:
        self.assertEqual(flatten({}), {})

    def test_empty_containers_are_kept_as_leaves(self) -> None:
        self.assertEqual(
            flatten({"a": {}, "b": [], "c": [[], {}]}),
            {"a": {}, "b": [], "c.0": [], "c.1": {}},
        )

    def test_dots_and_backslashes_in_keys_are_escaped(self) -> None:
        self.assertEqual(
            flatten({"a.b": {"c\\d": 1}, ".": 2}),
            {"a\\.b.c\\\\d": 1, "\\.": 2},
        )

    def test_digit_keys_are_escaped_to_differ_from_indices(self) -> None:
        self.assertEqual(
            flatten({"0": {"12": "x"}, "list": ["y"], "a1": 1, "": 3}),
            {"\\0.\\12": "x", "list.0": "y", "a1": 1, "": 3},
        )

    def test_empty_key_segments(self) -> None:
        self.assertEqual(flatten({"": {"": 1, "a": 2}}), {".": 1, ".a": 2})

    def test_output_follows_insertion_order(self) -> None:
        flat = flatten({"z": 1, "a": {"y": 2, "b": 3}})

        self.assertEqual(list(flat), ["z", "a.y", "a.b"])
        self.assertEqual(flatten({"z": 1, "a": {"y": 2, "b": 3}}), flat)

    def test_leaf_containers_are_not_aliased(self) -> None:
        inner: list = []
        flat = flatten({"a": inner})
        flat["a"].append(1)

        self.assertEqual(inner, [])

    def test_shared_non_cyclic_references_are_allowed(self) -> None:
        shared = {"k": 1}

        self.assertEqual(flatten({"a": shared, "b": [shared]}), {"a.k": 1, "b.0.k": 1})

    def test_rejects_non_dict_document(self) -> None:
        for value in ([], [1], "x", 1, None, (1,)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                flatten(value)  # type: ignore[arg-type]

    def test_rejects_non_string_keys(self) -> None:
        for document in ({1: "x"}, {"a": {None: 1}}, {"a": [{(1,): 2}]}):
            with self.subTest(document=document), self.assertRaises(TypeError):
                flatten(document)  # type: ignore[arg-type]

    def test_rejects_unsupported_values(self) -> None:
        for value in ((1, 2), {1, 2}, b"x", object(), 1j):
            with self.subTest(value=value):
                with self.assertRaises(TypeError) as ctx:
                    flatten({"a": [value]})
                self.assertIn("'a.0'", str(ctx.exception))

    def test_rejects_non_finite_floats(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                flatten({"a": {"b": value}})

    def test_rejects_reference_cycles(self) -> None:
        cyclic: dict = {"a": {}}
        cyclic["a"]["self"] = cyclic
        looped: list = []
        looped.append(looped)

        with self.assertRaises(ValueError):
            flatten(cyclic)
        with self.assertRaises(ValueError):
            flatten({"l": looped})


class TestUnflatten(unittest.TestCase):
    def test_rebuilds_nested_structure(self) -> None:
        flat = {"a.b": 1, "a.c.1": None, "a.c.0": True, "a.c.2.d": "x", "e": 2.5}

        self.assertEqual(
            unflatten(flat),
            {"a": {"b": 1, "c": [True, None, {"d": "x"}]}, "e": 2.5},
        )

    def test_empty_mapping(self) -> None:
        self.assertEqual(unflatten({}), {})

    def test_escapes_are_decoded(self) -> None:
        self.assertEqual(
            unflatten({"a\\.b.c\\\\d": 1, "\\0.\\12": 2}),
            {"a.b": {"c\\d": 1}, "0": {"12": 2}},
        )
        self.assertEqual(unflatten({".": 1, ".a": 2}), {"": {"": 1, "a": 2}})

    def test_empty_container_values(self) -> None:
        self.assertEqual(unflatten({"a": {}, "b.0": []}), {"a": {}, "b": [[]]})

    def test_leaf_containers_are_not_aliased(self) -> None:
        leaf: dict = {}
        result = unflatten({"a": leaf})
        result["a"]["x"] = 1

        self.assertEqual(leaf, {})

    def test_output_order_is_deterministic(self) -> None:
        result = unflatten({"z": 1, "a.y": 2, "a.b": 3, "l.1": "b", "l.0": "a"})

        self.assertEqual(list(result), ["z", "a", "l"])
        self.assertEqual(list(result["a"]), ["y", "b"])
        self.assertEqual(result["l"], ["a", "b"])

    def test_rejects_non_dict_input(self) -> None:
        for value in ([], [("a", 1)], "a", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                unflatten(value)  # type: ignore[arg-type]

    def test_rejects_non_string_keys(self) -> None:
        for flat in ({1: "x"}, {("a",): 1}, {None: 1}):
            with self.subTest(flat=flat), self.assertRaises(TypeError):
                unflatten(flat)  # type: ignore[arg-type]

    def test_rejects_unsupported_values(self) -> None:
        for value in ((), object(), b"x"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                unflatten({"a": value})
        with self.assertRaises(ValueError):
            unflatten({"a": float("nan")})

    def test_rejects_non_empty_container_values(self) -> None:
        for value in ({"b": 1}, [1]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                unflatten({"a": value})

    def test_rejects_prefix_collisions(self) -> None:
        cases = (
            {"a": 1, "a.b": 2},
            {"a.b": 2, "a": 1},
            {"a": {}, "a.b": 1},
            {"a.0": [], "a.0.0": 1},
            {"a.b.c": 1, "a.b": 2},
        )
        for flat in cases:
            with self.subTest(flat=flat):
                with self.assertRaises(ValueError) as ctx:
                    unflatten(flat)
                self.assertIn("key collision", str(ctx.exception))

    def test_rejects_list_and_object_collision(self) -> None:
        for flat in ({"a.0": 1, "a.x": 2}, {"a.x": 2, "a.0": 1}, {"a.b.0.c": 1, "a.b.k": 2}):
            with self.subTest(flat=flat):
                with self.assertRaises(ValueError) as ctx:
                    unflatten(flat)
                self.assertIn("both a list and an object", str(ctx.exception))

    def test_escaped_digit_key_coexists_with_named_keys(self) -> None:
        self.assertEqual(unflatten({"a.\\0": 1, "a.x": 2}), {"a": {"0": 1, "x": 2}})

    def test_rejects_root_list_index(self) -> None:
        with self.assertRaises(ValueError):
            unflatten({"0": 1})

    def test_rejects_list_index_gaps(self) -> None:
        for flat in ({"a.1": 1}, {"a.0": 1, "a.2": 2}, {"a.0.1": 1}):
            with self.subTest(flat=flat):
                with self.assertRaises(ValueError) as ctx:
                    unflatten(flat)
                self.assertIn("missing index", str(ctx.exception))

    def test_rejects_malformed_keys(self) -> None:
        for flat_key in ("a\\", "a.b\\", "\\"):
            with self.subTest(flat_key=flat_key):
                with self.assertRaises(ValueError) as ctx:
                    unflatten({flat_key: 1})
                self.assertIn("dangling escape", str(ctx.exception))

    def test_rejects_non_canonical_keys(self) -> None:
        for flat_key in ("a.01", "a.00", "\\a", "a.\\b", "a.\\-1"):
            with self.subTest(flat_key=flat_key):
                with self.assertRaises(ValueError) as ctx:
                    unflatten({flat_key: 1})
                self.assertIn("non-canonical", str(ctx.exception))


class TestRoundTrip(unittest.TestCase):
    DOCUMENTS = (
        {},
        {"a": 1},
        {"a": {"b": {"c": [1, [2, [3, {}]], []]}}},
        {"a.b": {"c.d": ["e.f"]}, "a": {"b": 1}},
        {"0": [0, {"1": 1}], "00": "x", "-1": None, "1.5": 1.5},
        {"": {"": [{"": ""}]}},
        {"back\\slash": {"\\.": True}, "trail.": False, "\\": 0},
        {"unicode": {"ключ": "значение", "١": "arabic digit"}},
        {"numbers": [0, -1, 2**70, -0.0, 1e-300, 1.7976931348623157e308]},
        {"empty": {"dict": {}, "list": [], "nested": [[{}], [[]]]}},
    )

    def test_unflatten_inverts_flatten(self) -> None:
        for document in self.DOCUMENTS:
            with self.subTest(document=document):
                flat = flatten(document)
                self.assertEqual(unflatten(flat), document)
                self.assertEqual(
                    json.dumps(unflatten(flat), sort_keys=True),
                    json.dumps(document, sort_keys=True),
                )

    def test_flatten_inverts_unflatten(self) -> None:
        for document in self.DOCUMENTS:
            with self.subTest(document=document):
                flat = flatten(document)
                self.assertEqual(flatten(unflatten(flat)), flat)

    def test_flat_values_are_leaves(self) -> None:
        for document in self.DOCUMENTS:
            for value in flatten(document).values():
                self.assertFalse(isinstance(value, (dict, list)) and value)

    def test_deterministic_across_runs(self) -> None:
        for document in self.DOCUMENTS:
            with self.subTest(document=document):
                first = flatten(document)
                self.assertEqual(list(first.items()), list(flatten(document).items()))
                self.assertEqual(
                    json.dumps(unflatten(first)), json.dumps(unflatten(dict(first)))
                )


if __name__ == "__main__":
    unittest.main()
