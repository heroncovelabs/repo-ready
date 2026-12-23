import unittest

from repo_ready.schema_mask_redactor_s23p1 import REDACTED, redact_fields


class TestKeyRedaction(unittest.TestCase):
    def test_redacts_matching_key_at_root(self) -> None:
        self.assertEqual(redact_fields({"password": "x", "name": "a"}, keys=["password"]), {"password": REDACTED, "name": "a"})

    def test_redacts_matching_key_at_any_depth(self) -> None:
        data = {"a": {"token": 1, "b": [{"token": 2, "c": 3}]}, "token": 4}
        self.assertEqual(
            redact_fields(data, keys=["token"]),
            {"a": {"token": REDACTED, "b": [{"token": REDACTED, "c": 3}]}, "token": REDACTED},
        )

    def test_key_names_are_case_sensitive_and_exact(self) -> None:
        data = {"Password": "x", "password_hash": "y", "passwords": "z", "password": "w"}
        self.assertEqual(
            redact_fields(data, keys=["password"]),
            {"Password": "x", "password_hash": "y", "passwords": "z", "password": REDACTED},
        )

    def test_redacts_whole_value_regardless_of_type(self) -> None:
        data = {"secret": {"nested": [1, 2, {"deep": True}]}, "other": 1}
        self.assertEqual(redact_fields(data, keys=["secret"]), {"secret": REDACTED, "other": 1})

    def test_matched_value_is_not_descended_into(self) -> None:
        data = {"secret": {"token": "inner"}}
        self.assertEqual(redact_fields(data, keys=["secret", "token"]), {"secret": REDACTED})

    def test_none_and_falsy_values_are_redacted(self) -> None:
        data = {"a": None, "b": 0, "c": "", "d": False}
        self.assertEqual(
            redact_fields(data, keys=["a", "b", "c", "d"]),
            {"a": REDACTED, "b": REDACTED, "c": REDACTED, "d": REDACTED},
        )

    def test_no_keys_returns_equal_copy(self) -> None:
        data = {"a": [1, {"b": "c"}]}
        result = redact_fields(data)
        self.assertEqual(result, data)
        self.assertIsNot(result, data)
        self.assertIsNot(result["a"], data["a"])

    def test_missing_keys_leave_data_unchanged(self) -> None:
        data = {"a": {"b": 1}}
        self.assertEqual(redact_fields(data, keys=["zzz"]), data)


class TestPathRedaction(unittest.TestCase):
    def test_redacts_exact_dotted_path_only(self) -> None:
        data = {"user": {"password": "p"}, "password": "root", "x": {"user": {"password": "q"}}}
        self.assertEqual(
            redact_fields(data, paths=["user.password"]),
            {"user": {"password": REDACTED}, "password": "root", "x": {"user": {"password": "q"}}},
        )

    def test_path_does_not_match_partial_prefix(self) -> None:
        data = {"user": {"password": "p"}}
        self.assertEqual(redact_fields(data, paths=["user.pass"]), data)
        self.assertEqual(redact_fields(data, paths=["user"]), {"user": REDACTED})

    def test_path_through_lists_skips_indices(self) -> None:
        data = {"items": [{"secret": 1}, {"secret": 2, "keep": 3}]}
        self.assertEqual(
            redact_fields(data, paths=["items.secret"]),
            {"items": [{"secret": REDACTED}, {"secret": REDACTED, "keep": 3}]},
        )

    def test_path_through_list_of_lists_and_tuples(self) -> None:
        data = {"a": ([{"b": 1}], [[{"b": 2}]])}
        self.assertEqual(redact_fields(data, paths=["a.b"]), {"a": ([{"b": REDACTED}], [[{"b": REDACTED}]])})

    def test_deep_path(self) -> None:
        data = {"a": {"b": {"c": {"d": "v", "e": "w"}}}}
        self.assertEqual(redact_fields(data, paths=["a.b.c.d"]), {"a": {"b": {"c": {"d": REDACTED, "e": "w"}}}})

    def test_keys_and_paths_combine(self) -> None:
        data = {"token": 1, "db": {"password": 2, "host": "h"}, "other": {"password": 3}}
        self.assertEqual(
            redact_fields(data, keys=["token"], paths=["db.password"]),
            {"token": REDACTED, "db": {"password": REDACTED, "host": "h"}, "other": {"password": 3}},
        )

    def test_keys_and_paths_accept_any_iterable(self) -> None:
        data = {"a": 1, "b": {"c": 2}}
        self.assertEqual(redact_fields(data, keys=("a",), paths=iter(["b.c"])), {"a": REDACTED, "b": {"c": REDACTED}})
        self.assertEqual(redact_fields(data, keys={"a"}), {"a": REDACTED, "b": {"c": 2}})


class TestStructures(unittest.TestCase):
    def test_scalars_pass_through(self) -> None:
        for value in ("text", 0, 1.5, True, None):
            self.assertEqual(redact_fields(value, keys=["password"]), value)

    def test_root_list_is_redacted(self) -> None:
        self.assertEqual(redact_fields([{"password": 1}, {"x": 2}], keys=["password"]), [{"password": REDACTED}, {"x": 2}])

    def test_root_tuple_stays_tuple(self) -> None:
        self.assertEqual(redact_fields(({"password": 1},), keys=["password"]), ({"password": REDACTED},))

    def test_tuple_type_is_preserved_and_list_type_too(self) -> None:
        data = {"t": (1, 2), "l": [1, 2]}
        result = redact_fields(data)
        self.assertIsInstance(result["t"], tuple)
        self.assertIsInstance(result["l"], list)

    def test_empty_containers(self) -> None:
        self.assertEqual(redact_fields({}, keys=["a"]), {})
        self.assertEqual(redact_fields([], keys=["a"]), [])
        self.assertEqual(redact_fields({"a": {}, "b": []}, keys=["a"]), {"a": REDACTED, "b": []})

    def test_custom_replacement(self) -> None:
        self.assertEqual(redact_fields({"a": 1}, keys=["a"], replacement="***"), {"a": "***"})

    def test_input_is_not_mutated(self) -> None:
        data = {"a": {"password": "p"}, "items": [{"password": "q"}]}
        snapshot = {"a": {"password": "p"}, "items": [{"password": "q"}]}
        redact_fields(data, keys=["password"], paths=["a.password"])
        self.assertEqual(data, snapshot)

    def test_shared_references_are_each_redacted(self) -> None:
        shared = {"password": "p"}
        result = redact_fields({"x": shared, "y": [shared]}, keys=["password"])
        self.assertEqual(result, {"x": {"password": REDACTED}, "y": [{"password": REDACTED}]})

    def test_repeated_calls_are_deterministic_and_keep_key_order(self) -> None:
        data = {"z": {"password": 1}, "a": 2, "m": [{"password": 3, "b": 4}]}
        first = redact_fields(data, keys=["password"])
        second = redact_fields(data, keys=["password"])
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["z", "a", "m"])
        self.assertEqual(list(first["m"][0]), ["password", "b"])


class TestInvalidInput(unittest.TestCase):
    def test_bare_string_keys_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({"password": 1}, keys="password")

    def test_bare_string_paths_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({"a": {"b": 1}}, paths="a.b")

    def test_non_string_key_name_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({"a": 1}, keys=[1])

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({"a": 1}, paths=[("a",)])

    def test_non_iterable_keys_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({"a": 1}, keys=42)

    def test_non_string_replacement_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({"a": 1}, keys=["a"], replacement=None)  # type: ignore[arg-type]

    def test_empty_key_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_fields({"": 1}, keys=[""])

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_fields({"a": 1}, paths=[""])

    def test_path_with_empty_segment_rejected(self) -> None:
        for path in ("a..b", ".a", "a.", "."):
            with self.subTest(path=path), self.assertRaises(ValueError):
                redact_fields({"a": 1}, paths=[path])

    def test_non_string_mapping_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({1: "x"})

    def test_non_string_nested_mapping_key_reports_location(self) -> None:
        with self.assertRaisesRegex(TypeError, "a.b"):
            redact_fields({"a": {"b": {1: "x"}}})

    def test_unsupported_value_type_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "root"):
            redact_fields({1, 2})
        with self.assertRaisesRegex(TypeError, "a.b"):
            redact_fields({"a": {"b": object()}})

    def test_unsupported_value_inside_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_fields({"a": [object()]})

    def test_cyclic_mapping_rejected(self) -> None:
        data: dict[str, object] = {"a": 1}
        data["self"] = data
        with self.assertRaises(ValueError):
            redact_fields(data, keys=["zzz"])

    def test_cyclic_list_rejected(self) -> None:
        data: list[object] = [1]
        data.append(data)
        with self.assertRaises(ValueError):
            redact_fields(data)


if __name__ == "__main__":
    unittest.main()
