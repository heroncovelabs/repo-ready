import dataclasses
import unittest

from repo_ready.d28a_manifest_diff_001 import (
    MAX_DEPTH,
    FieldChange,
    ManifestDiff,
    ManifestValidationError,
    diff_manifests,
    validate_manifest,
)


def nested(depth: int) -> dict:
    """A mapping nested exactly ``depth`` containers deep (depth >= 1)."""
    value: object = "leaf"
    for _ in range(depth - 1):
        value = {"k": value}
    return {"k": value}


class TestHappyPaths(unittest.TestCase):
    def test_identical_manifests_yield_empty_diff(self) -> None:
        m = {"version": "1.2.3", "python": ">=3.11"}
        diff = diff_manifests(m, dict(m))
        self.assertTrue(diff.is_empty)
        self.assertEqual(diff, ManifestDiff())

    def test_added_field(self) -> None:
        diff = diff_manifests({"a": 1}, {"a": 1, "b": "new"})
        self.assertEqual(diff.added, (FieldChange("b", "added", None, "new"),))
        self.assertEqual(diff.removed, ())
        self.assertEqual(diff.changed, ())
        self.assertFalse(diff.is_empty)

    def test_removed_field(self) -> None:
        diff = diff_manifests({"a": 1, "b": "old"}, {"a": 1})
        self.assertEqual(diff.removed, (FieldChange("b", "removed", "old", None),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.changed, ())

    def test_changed_field_carries_both_values(self) -> None:
        diff = diff_manifests({"version": "1.0.0"}, {"version": "1.1.0"})
        self.assertEqual(
            diff.changed, (FieldChange("version", "changed", "1.0.0", "1.1.0"),)
        )

    def test_nested_change_reported_against_top_level_field(self) -> None:
        before = {"deps": {"requests": "2.0", "six": "1.16"}}
        after = {"deps": {"requests": "2.1", "six": "1.16"}}
        diff = diff_manifests(before, after)
        self.assertEqual(len(diff.changed), 1)
        self.assertEqual(diff.changed[0].name, "deps")
        self.assertEqual(diff.changed[0].before, before["deps"])
        self.assertEqual(diff.changed[0].after, after["deps"])

    def test_list_order_matters(self) -> None:
        diff = diff_manifests({"tags": ["a", "b"]}, {"tags": ["b", "a"]})
        self.assertEqual([c.name for c in diff.changed], ["tags"])

    def test_tuple_and_list_are_treated_alike(self) -> None:
        diff = diff_manifests({"t": (1, 2)}, {"t": [1, 2]})
        self.assertTrue(diff.is_empty)

    def test_mixed_changes_are_grouped(self) -> None:
        diff = diff_manifests(
            {"keep": 1, "gone": 2, "bump": 3},
            {"keep": 1, "new": 4, "bump": 5},
        )
        self.assertEqual([c.name for c in diff.added], ["new"])
        self.assertEqual([c.name for c in diff.removed], ["gone"])
        self.assertEqual([c.name for c in diff.changed], ["bump"])

    def test_entries_sorted_by_name_then_kind(self) -> None:
        diff = diff_manifests(
            {"b": 1, "c": 1, "x": 1},
            {"a": 1, "b": 2},
        )
        self.assertEqual(
            [(c.name, c.kind) for c in diff.entries()],
            [("a", "added"), ("b", "changed"), ("c", "removed"), ("x", "removed")],
        )

    def test_is_frozen(self) -> None:
        diff = diff_manifests({"a": 1}, {"a": 2})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.changed = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.changed[0].name = "x"  # type: ignore[misc]


class TestDeterminism(unittest.TestCase):
    def test_output_independent_of_insertion_order(self) -> None:
        a = {"z": 1, "m": 2, "a": 3}
        b = {"a": 3, "m": 2, "z": 1}
        c = {"m": 9, "z": 0, "q": 1}
        d = {"a": 0, "q": 1, "m": 2}
        self.assertEqual(diff_manifests(a, c), diff_manifests(b, c))
        self.assertEqual(diff_manifests(c, a), diff_manifests(c, b))
        self.assertEqual(diff_manifests(a, d).entries(), diff_manifests(b, d).entries())

    def test_repeated_calls_are_equal(self) -> None:
        before = {"x": [1], "y": {"n": 1}}
        after = {"x": [2], "z": None}
        self.assertEqual(diff_manifests(before, after), diff_manifests(before, after))


class TestStrictTypeComparison(unittest.TestCase):
    def test_bool_is_not_int(self) -> None:
        diff = diff_manifests({"flag": True}, {"flag": 1})
        self.assertEqual([c.kind for c in diff.changed], ["changed"])

    def test_int_is_not_float(self) -> None:
        diff = diff_manifests({"n": 1}, {"n": 1.0})
        self.assertEqual([c.kind for c in diff.changed], ["changed"])

    def test_none_value_differs_from_missing_field(self) -> None:
        diff = diff_manifests({}, {"a": None})
        self.assertEqual(diff.added, (FieldChange("a", "added", None, None),))

    def test_nested_type_mismatch_is_a_change(self) -> None:
        diff = diff_manifests({"d": {"k": 0}}, {"d": {"k": False}})
        self.assertEqual([c.name for c in diff.changed], ["d"])


class TestBoundaryValues(unittest.TestCase):
    def test_empty_manifests(self) -> None:
        self.assertTrue(diff_manifests({}, {}).is_empty)

    def test_empty_before_all_added(self) -> None:
        diff = diff_manifests({}, {"b": 1, "a": 2})
        self.assertEqual([c.name for c in diff.added], ["a", "b"])
        self.assertEqual(diff.removed, ())

    def test_empty_after_all_removed(self) -> None:
        diff = diff_manifests({"b": 1, "a": 2}, {})
        self.assertEqual([c.name for c in diff.removed], ["a", "b"])
        self.assertEqual(diff.added, ())

    def test_empty_string_value_is_a_value(self) -> None:
        diff = diff_manifests({"a": ""}, {"a": None})
        self.assertEqual(diff.changed, (FieldChange("a", "changed", "", None),))

    def test_zero_and_negative_numbers(self) -> None:
        diff = diff_manifests({"a": 0, "b": -1}, {"a": -0, "b": -2})
        self.assertEqual([c.name for c in diff.changed], ["b"])

    def test_large_integers_and_floats(self) -> None:
        big = 10**30
        diff = diff_manifests({"n": big, "f": 1e308}, {"n": big + 1, "f": 1e308})
        self.assertEqual([c.name for c in diff.changed], ["n"])

    def test_max_depth_accepted(self) -> None:
        validate_manifest({"x": nested(MAX_DEPTH - 1)})
        diff = diff_manifests({"x": nested(MAX_DEPTH - 1)}, {"x": nested(MAX_DEPTH - 1)})
        self.assertTrue(diff.is_empty)

    def test_unicode_field_names_sorted_by_codepoint(self) -> None:
        diff = diff_manifests({}, {"é": 1, "z": 1, "A": 1})
        self.assertEqual([c.name for c in diff.added], ["A", "z", "é"])


class TestNoSideEffects(unittest.TestCase):
    def test_inputs_are_not_mutated(self) -> None:
        before = {"deps": {"a": [1, 2]}, "v": "1"}
        after = {"deps": {"a": [1, 3]}, "w": 1}
        before_copy = {"deps": {"a": [1, 2]}, "v": "1"}
        after_copy = {"deps": {"a": [1, 3]}, "w": 1}
        diff_manifests(before, after)
        self.assertEqual(before, before_copy)
        self.assertEqual(after, after_copy)

    def test_result_values_are_copies(self) -> None:
        before = {"deps": {"a": 1}}
        diff = diff_manifests(before, {"deps": {"a": 2}})
        diff.changed[0].before["a"] = 99
        self.assertEqual(before, {"deps": {"a": 1}})

    def test_added_and_removed_values_are_copies(self) -> None:
        payload = {"a": [1]}
        diff = diff_manifests({}, {"x": payload})
        diff.added[0].after["a"].append(2)
        self.assertEqual(payload, {"a": [1]})


class TestInvalidInputs(unittest.TestCase):
    def assertInvalid(self, before: object, after: object, fragment: str) -> None:
        with self.assertRaises(ManifestValidationError) as ctx:
            diff_manifests(before, after)
        self.assertIn(fragment, str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ManifestValidationError, ValueError))

    def test_before_must_be_mapping(self) -> None:
        self.assertInvalid([], {}, "before must be a mapping, got list")

    def test_after_must_be_mapping(self) -> None:
        self.assertInvalid({}, None, "after must be a mapping, got NoneType")

    def test_string_is_not_a_manifest(self) -> None:
        self.assertInvalid("{}", {}, "before must be a mapping")

    def test_non_string_field_name_rejected(self) -> None:
        self.assertInvalid({1: "x"}, {}, "field names must be str, got int")

    def test_empty_field_name_rejected(self) -> None:
        self.assertInvalid({"": 1}, {}, "non-empty")

    def test_whitespace_field_name_rejected(self) -> None:
        self.assertInvalid({}, {"   ": 1}, "after field names must be non-empty")

    def test_unsupported_value_type_rejected(self) -> None:
        self.assertInvalid({"a": object()}, {}, "before['a'] has unsupported type object")

    def test_set_value_rejected(self) -> None:
        self.assertInvalid({}, {"s": {1, 2}}, "after['s'] has unsupported type set")

    def test_nan_rejected(self) -> None:
        self.assertInvalid({"f": float("nan")}, {}, "must be a finite number")

    def test_infinity_rejected(self) -> None:
        self.assertInvalid({}, {"f": float("inf")}, "must be a finite number")

    def test_nested_non_string_key_rejected(self) -> None:
        self.assertInvalid({"d": {2: "x"}}, {}, "keys must be str, got int")

    def test_nested_invalid_value_path_reported(self) -> None:
        self.assertInvalid({"d": [1, {"e": b"raw"}]}, {}, "before['d'][1]['e'] has unsupported type bytes")

    def test_depth_limit_exceeded_rejected(self) -> None:
        self.assertInvalid({"x": nested(MAX_DEPTH + 1)}, {}, "exceeds maximum nesting depth")

    def test_self_referencing_list_hits_depth_limit(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        self.assertInvalid({"c": cyclic}, {}, "exceeds maximum nesting depth")


class TestValidateManifest(unittest.TestCase):
    def test_returns_plain_dict_copy(self) -> None:
        src = {"a": [1, {"b": 2}]}
        out = validate_manifest(src)
        self.assertIsInstance(out, dict)
        self.assertEqual(out, src)
        out["a"][1]["b"] = 3
        self.assertEqual(src["a"][1]["b"], 2)

    def test_empty_mapping_is_valid(self) -> None:
        self.assertEqual(validate_manifest({}), {})

    def test_label_appears_in_error(self) -> None:
        with self.assertRaises(ManifestValidationError) as ctx:
            validate_manifest(42, label="release")
        self.assertIn("release must be a mapping, got int", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
