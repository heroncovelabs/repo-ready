import copy
import json
import unittest

from repo_ready.schema_mask_redactor_m23p1 import DEFAULT_PLACEHOLDER, redact

R = DEFAULT_PLACEHOLDER


class TestKeyRedaction(unittest.TestCase):
    def test_redacts_top_level_key(self) -> None:
        self.assertEqual(
            redact({"user": "alice", "password": "hunter2"}, keys={"password"}),
            {"user": "alice", "password": R},
        )

    def test_redacts_key_at_any_depth(self) -> None:
        data = {"a": {"b": {"token": "t1"}, "token": "t2"}, "c": [{"token": "t3"}]}
        self.assertEqual(
            redact(data, keys=["token"]),
            {"a": {"b": {"token": R}, "token": R}, "c": [{"token": R}]},
        )

    def test_redacts_whole_subtree_value(self) -> None:
        data = {"secret": {"nested": [1, 2, {"x": "y"}]}, "ok": 1}
        self.assertEqual(redact(data, keys={"secret"}), {"secret": R, "ok": 1})

    def test_matching_is_case_sensitive(self) -> None:
        data = {"Password": "a", "password": "b"}
        self.assertEqual(redact(data, keys={"password"}), {"Password": "a", "password": R})

    def test_multiple_keys(self) -> None:
        data = {"password": "p", "api_key": "k", "name": "n"}
        self.assertEqual(
            redact(data, keys=("password", "api_key")),
            {"password": R, "api_key": R, "name": "n"},
        )

    def test_key_inside_nested_lists(self) -> None:
        data = [[{"pin": 1234}], [[{"pin": 5678, "id": 1}]]]
        self.assertEqual(redact(data, keys={"pin"}), [[{"pin": R}], [[{"pin": R, "id": 1}]]])

    def test_key_with_dot_matches_literally(self) -> None:
        self.assertEqual(redact({"a.b": 1, "a": {"b": 2}}, keys={"a.b"}), {"a.b": R, "a": {"b": 2}})


class TestPathRedaction(unittest.TestCase):
    def test_redacts_exact_dotted_path_only(self) -> None:
        data = {"db": {"password": "p1"}, "password": "p2", "other": {"password": "p3"}}
        self.assertEqual(
            redact(data, paths={"db.password"}),
            {"db": {"password": R}, "password": "p2", "other": {"password": "p3"}},
        )

    def test_single_segment_path_is_root_only(self) -> None:
        data = {"token": "a", "inner": {"token": "b"}}
        self.assertEqual(redact(data, paths={"token"}), {"token": R, "inner": {"token": "b"}})

    def test_lists_are_transparent_for_paths(self) -> None:
        data = {"users": [{"name": "a", "token": "x"}, {"name": "b", "token": "y"}, "plain"]}
        self.assertEqual(
            redact(data, paths={"users.token"}),
            {"users": [{"name": "a", "token": R}, {"name": "b", "token": R}, "plain"]},
        )

    def test_root_list_with_path(self) -> None:
        data = [{"auth": {"secret": 1}}, {"auth": {"secret": 2, "user": "u"}}]
        self.assertEqual(
            redact(data, paths=["auth.secret"]),
            [{"auth": {"secret": R}}, {"auth": {"secret": R, "user": "u"}}],
        )

    def test_missing_path_is_noop(self) -> None:
        data = {"a": {"b": 1}}
        self.assertEqual(redact(data, paths={"a.c", "x.y.z", "a.b.c"}), data)

    def test_path_prefix_redacts_subtree(self) -> None:
        self.assertEqual(redact({"a": {"b": {"c": 1}}}, paths={"a.b"}), {"a": {"b": R}})

    def test_keys_and_paths_combined(self) -> None:
        data = {"cfg": {"host": "h", "port": 1}, "nested": {"password": "p"}}
        self.assertEqual(
            redact(data, keys={"password"}, paths={"cfg.host"}),
            {"cfg": {"host": R, "port": 1}, "nested": {"password": R}},
        )


class TestOutputProperties(unittest.TestCase):
    def test_custom_placeholder(self) -> None:
        self.assertEqual(redact({"pw": "x"}, keys={"pw"}, placeholder="***"), {"pw": "***"})

    def test_empty_placeholder_allowed(self) -> None:
        self.assertEqual(redact({"pw": "x"}, keys={"pw"}, placeholder=""), {"pw": ""})

    def test_input_not_mutated(self) -> None:
        data = {"a": [{"password": "p"}], "b": {"password": "q"}}
        snapshot = copy.deepcopy(data)
        result = redact(data, keys={"password"})
        self.assertEqual(data, snapshot)
        self.assertIsNot(result, data)
        self.assertIsNot(result["a"], data["a"])

    def test_returns_new_containers_when_nothing_redacted(self) -> None:
        data = {"a": [1, {"b": 2}]}
        result = redact(data)
        self.assertEqual(result, data)
        self.assertIsNot(result, data)
        self.assertIsNot(result["a"], data["a"])

    def test_preserves_key_order_and_is_deterministic(self) -> None:
        data = {"z": 1, "password": "p", "a": {"y": 2, "token": "t", "b": 3}}
        first = redact(data, keys={"password", "token"})
        second = redact(data, keys=["token", "password"])
        self.assertEqual(list(first), ["z", "password", "a"])
        self.assertEqual(list(first["a"]), ["y", "token", "b"])
        self.assertEqual(json.dumps(first), json.dumps(second))

    def test_scalars_and_empty_containers_pass_through(self) -> None:
        for value in ("s", 0, 1.5, True, False, None, {}, []):
            with self.subTest(value=value):
                self.assertEqual(redact(value, keys={"x"}, paths={"x.y"}), value)

    def test_duplicate_selectors_are_harmless(self) -> None:
        self.assertEqual(redact({"k": 1}, keys=["k", "k"], paths=["k", "k"]), {"k": R})

    def test_accepts_generators(self) -> None:
        self.assertEqual(redact({"k": 1}, keys=(k for k in ["k"])), {"k": R})

    def test_round_trips_through_json(self) -> None:
        data = json.loads('{"a": [{"secret": 1, "n": null}], "b": true}')
        self.assertEqual(
            json.loads(json.dumps(redact(data, keys={"secret"}))),
            {"a": [{"secret": R, "n": None}], "b": True},
        )


class TestInvalidInput(unittest.TestCase):
    def test_keys_as_bare_string_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "keys must be an iterable"):
            redact({}, keys="password")  # type: ignore[arg-type]

    def test_paths_as_bare_string_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "paths must be an iterable"):
            redact({}, paths="a.b")  # type: ignore[arg-type]

    def test_keys_non_iterable_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "keys must be an iterable"):
            redact({}, keys=5)  # type: ignore[arg-type]

    def test_non_string_key_entry_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "keys entries must be strings"):
            redact({}, keys=["ok", 3])  # type: ignore[list-item]

    def test_non_string_path_entry_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "paths entries must be strings"):
            redact({}, paths=[None])  # type: ignore[list-item]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            redact({}, keys=[""])

    def test_empty_path_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            redact({}, paths=[""])

    def test_path_with_empty_segment_rejected(self) -> None:
        for path in ("a..b", ".a", "a."):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "empty segment"):
                    redact({}, paths=[path])

    def test_non_string_placeholder_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "placeholder must be a string"):
            redact({}, placeholder=None)  # type: ignore[arg-type]

    def test_non_string_dict_key_rejected_with_location(self) -> None:
        with self.assertRaisesRegex(TypeError, r"non-string key 1 at a\.b"):
            redact({"a": {"b": {1: "x"}}})

    def test_unsupported_value_rejected_with_location(self) -> None:
        with self.assertRaisesRegex(TypeError, r"unsupported value of type set at cfg\.items"):
            redact({"cfg": {"items": {1, 2}}})

    def test_unsupported_root_value_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "tuple at <root>"):
            redact((1, 2))

    def test_unsupported_value_under_redacted_key_is_not_inspected(self) -> None:
        self.assertEqual(redact({"secret": object()}, keys={"secret"}), {"secret": R})


if __name__ == "__main__":
    unittest.main()
