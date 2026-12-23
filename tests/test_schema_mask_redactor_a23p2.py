import copy
import json
import unittest

from repo_ready.schema_mask_redactor_a23p2 import DEFAULT_MASK, redact


class TestRedactHappyPaths(unittest.TestCase):
    def test_key_name_redacted_at_any_depth(self) -> None:
        data = {
            "password": "hunter2",
            "user": {"name": "ada", "password": "hunter2"},
            "items": [{"password": "x", "id": 1}],
        }
        self.assertEqual(
            redact(data, keys=["password"]),
            {
                "password": DEFAULT_MASK,
                "user": {"name": "ada", "password": DEFAULT_MASK},
                "items": [{"password": DEFAULT_MASK, "id": 1}],
            },
        )

    def test_dotted_path_only_matches_from_root(self) -> None:
        data = {
            "db": {"password": "hunter2", "host": "localhost"},
            "password": "keep",
            "other": {"db": {"password": "keep"}},
        }
        self.assertEqual(
            redact(data, paths=["db.password"]),
            {
                "db": {"password": DEFAULT_MASK, "host": "localhost"},
                "password": "keep",
                "other": {"db": {"password": "keep"}},
            },
        )

    def test_lists_are_transparent_for_paths(self) -> None:
        data = {"users": [{"token": "a", "id": 1}, {"token": "b", "id": 2}]}
        self.assertEqual(
            redact(data, paths=["users.token"]),
            {"users": [{"token": DEFAULT_MASK, "id": 1}, {"token": DEFAULT_MASK, "id": 2}]},
        )

    def test_nested_lists_are_transparent(self) -> None:
        data = {"grid": [[{"secret": 1}], [{"secret": 2, "ok": 3}]]}
        self.assertEqual(
            redact(data, paths=["grid.secret"]),
            {"grid": [[{"secret": DEFAULT_MASK}], [{"secret": DEFAULT_MASK, "ok": 3}]]},
        )

    def test_keys_and_paths_combined(self) -> None:
        data = {"api_key": "k", "conf": {"user": "u", "pin": 1234}}
        self.assertEqual(
            redact(data, keys={"api_key"}, paths=("conf.pin",)),
            {"api_key": DEFAULT_MASK, "conf": {"user": "u", "pin": DEFAULT_MASK}},
        )

    def test_whole_subtree_replaced(self) -> None:
        data = {"credentials": {"user": "u", "pass": "p"}, "x": 1}
        self.assertEqual(
            redact(data, keys=["credentials"]),
            {"credentials": DEFAULT_MASK, "x": 1},
        )

    def test_custom_mask(self) -> None:
        self.assertEqual(redact({"a": 1}, keys=["a"], mask="***"), {"a": "***"})
        self.assertEqual(redact({"a": 1}, keys=["a"], mask=None), {"a": None})
        self.assertEqual(redact({"a": "s"}, keys=["a"], mask=0), {"a": 0})

    def test_case_insensitive_matching(self) -> None:
        data = {"Password": "p", "DB": {"Token": "t"}, "keep": 1}
        self.assertEqual(
            redact(data, keys=["PASSWORD"], paths=["db.token"], case_sensitive=False),
            {"Password": DEFAULT_MASK, "DB": {"Token": DEFAULT_MASK}, "keep": 1},
        )

    def test_case_sensitive_by_default(self) -> None:
        data = {"Password": "p", "db": {"Token": "t"}}
        self.assertEqual(redact(data, keys=["password"], paths=["db.token"]), data)

    def test_generator_selectors_accepted(self) -> None:
        names = (name for name in ["a", "b"])
        self.assertEqual(
            redact({"a": 1, "b": 2, "c": 3}, keys=names),
            {"a": DEFAULT_MASK, "b": DEFAULT_MASK, "c": 3},
        )


class TestRedactEdgeCases(unittest.TestCase):
    def test_input_not_mutated(self) -> None:
        data = {"a": {"secret": [1, 2]}, "b": [{"secret": 3}]}
        original = copy.deepcopy(data)
        result = redact(data, keys=["secret"])
        self.assertEqual(data, original)
        self.assertIsNot(result, data)
        self.assertIsNot(result["b"], data["b"])

    def test_key_order_preserved_and_deterministic(self) -> None:
        data = {"z": 1, "secret": 2, "a": 3}
        first = redact(data, keys=["secret"])
        second = redact(data, keys=["secret"])
        self.assertEqual(list(first), ["z", "secret", "a"])
        self.assertEqual(json.dumps(first), json.dumps(second))

    def test_scalars_and_empty_containers_pass_through(self) -> None:
        for value in ("text", 1, 1.5, True, False, None, {}, []):
            with self.subTest(value=value):
                self.assertEqual(redact(value, keys=["x"]), value)

    def test_top_level_list(self) -> None:
        self.assertEqual(
            redact([{"secret": 1}, 2, "s"], paths=["secret"]),
            [{"secret": DEFAULT_MASK}, 2, "s"],
        )

    def test_no_match_returns_equal_copy(self) -> None:
        data = {"a": [1, {"b": None}]}
        self.assertEqual(redact(data, keys=["missing"], paths=["a.c"]), data)

    def test_path_through_scalar_is_ignored(self) -> None:
        data = {"a": "scalar"}
        self.assertEqual(redact(data, paths=["a.b.c"]), data)

    def test_prefix_path_does_not_match_deeper_key(self) -> None:
        data = {"a": {"b": {"c": 1}}}
        self.assertEqual(
            redact(data, paths=["a.c"]),
            data,
        )
        self.assertEqual(
            redact(data, paths=["a.b"]),
            {"a": {"b": DEFAULT_MASK}},
        )

    def test_shared_reference_is_not_a_cycle(self) -> None:
        shared = {"secret": 1}
        data = {"a": shared, "b": shared, "c": [shared, shared]}
        result = redact(data, keys=["secret"])
        masked = {"secret": DEFAULT_MASK}
        self.assertEqual(result, {"a": masked, "b": masked, "c": [masked, masked]})

    def test_duplicate_selectors_are_harmless(self) -> None:
        self.assertEqual(
            redact({"a": 1}, keys=["a", "a"], paths=["a", "a"]),
            {"a": DEFAULT_MASK},
        )

    def test_matched_value_not_validated(self) -> None:
        # Redacted subtrees are replaced wholesale, never traversed.
        self.assertEqual(redact({"a": {1: object()}}, keys=["a"]), {"a": DEFAULT_MASK})


class TestRedactErrors(unittest.TestCase):
    def test_no_selectors(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one"):
            redact({"a": 1})
        with self.assertRaisesRegex(ValueError, "at least one"):
            redact({"a": 1}, keys=[], paths=[])

    def test_bare_string_selectors_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "single string"):
            redact({"a": 1}, keys="a")
        with self.assertRaisesRegex(TypeError, "single string"):
            redact({"a": 1}, paths="a.b")

    def test_non_string_selectors_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "key names must be strings"):
            redact({"a": 1}, keys=[1])
        with self.assertRaisesRegex(TypeError, "paths must be strings"):
            redact({"a": 1}, paths=[None])

    def test_non_iterable_selectors_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact({"a": 1}, keys=5)

    def test_empty_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            redact({"a": 1}, keys=[""])

    def test_malformed_paths_rejected(self) -> None:
        for path in ("", ".a", "a.", "a..b"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "empty segment"):
                    redact({"a": 1}, paths=[path])

    def test_invalid_mask_rejected(self) -> None:
        for mask in ({}, [], object()):
            with self.subTest(mask=mask):
                with self.assertRaisesRegex(TypeError, "mask"):
                    redact({"a": 1}, keys=["a"], mask=mask)

    def test_invalid_case_sensitive_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "case_sensitive"):
            redact({"a": 1}, keys=["a"], case_sensitive="yes")  # type: ignore[arg-type]

    def test_non_json_values_rejected(self) -> None:
        for value in ({"a": (1, 2)}, [{1, 2}], {"a": b"bytes"}, object()):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "unsupported JSON value"):
                    redact(value, keys=["x"])

    def test_non_string_object_keys_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "object keys must be strings"):
            redact({"ok": {1: "v"}}, keys=["x"])

    def test_reference_cycle_rejected(self) -> None:
        data: dict = {"a": 1}
        data["self"] = data
        with self.assertRaisesRegex(ValueError, "cycle"):
            redact(data, keys=["x"])
        items: list = []
        items.append(items)
        with self.assertRaisesRegex(ValueError, "cycle"):
            redact(items, keys=["x"])


if __name__ == "__main__":
    unittest.main()
