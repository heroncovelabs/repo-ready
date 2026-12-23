import copy
import unittest

from repo_ready.schema_mask_redactor_a23p2_d23m2_081 import (
    DEFAULT_MASK,
    RedactionError,
    redact,
)


class TestRedact(unittest.TestCase):
    def test_key_any_depth(self) -> None:
        data = {"password": "a", "x": {"password": "b", "y": [{"password": "c", "ok": 1}]}}
        out = redact(data, keys=["password"])
        self.assertEqual(
            out,
            {"password": DEFAULT_MASK, "x": {"password": DEFAULT_MASK, "y": [{"password": DEFAULT_MASK, "ok": 1}]}},
        )

    def test_path_only_matches_from_root(self) -> None:
        data = {"a": {"token": "t"}, "token": "r", "b": {"a": {"token": "n"}}}
        out = redact(data, paths=["a.token"])
        self.assertEqual(out["a"]["token"], DEFAULT_MASK)
        self.assertEqual(out["token"], "r")
        self.assertEqual(out["b"]["a"]["token"], "n")

    def test_path_through_lists(self) -> None:
        data = {"users": [{"ssn": "1", "n": "a"}, {"ssn": "2"}]}
        out = redact(data, paths=["users.ssn"])
        self.assertEqual(out, {"users": [{"ssn": DEFAULT_MASK, "n": "a"}, {"ssn": DEFAULT_MASK}]})

    def test_redacts_whole_subtree(self) -> None:
        out = redact({"secret": {"a": [1, 2]}, "k": 1}, keys=["secret"], mask="X")
        self.assertEqual(out, {"secret": "X", "k": 1})

    def test_no_mutation_and_determinism(self) -> None:
        data = {"a": {"p": 1}, "l": [{"p": 2}]}
        snap = copy.deepcopy(data)
        first = redact(data, keys=["p"])
        self.assertEqual(data, snap)
        self.assertEqual(first, redact(data, keys=["p"]))
        self.assertIsNot(first["l"], data["l"])

    def test_case_sensitive_and_no_substring(self) -> None:
        data = {"Password": 1, "password_hint": 2}
        self.assertEqual(redact(data, keys=["password"]), data)

    def test_scalars_and_empty(self) -> None:
        self.assertEqual(redact(5, keys=["a"]), 5)
        self.assertIsNone(redact(None, keys=["a"]))
        self.assertEqual(redact({}, keys=["a"]), {})
        self.assertEqual(redact([], keys=["a"]), [])

    def test_tuple_becomes_list(self) -> None:
        self.assertEqual(redact(({"a": 1},), keys=["a"]), [{"a": DEFAULT_MASK}])

    def test_keys_and_paths_together(self) -> None:
        out = redact({"a": {"b": 1}, "c": 2}, keys=["c"], paths=["a.b"])
        self.assertEqual(out, {"a": {"b": DEFAULT_MASK}, "c": DEFAULT_MASK})

    def test_invalid_config(self) -> None:
        for kwargs in (
            {},
            {"keys": []},
            {"keys": "abc"},
            {"keys": [""]},
            {"keys": [1]},
            {"keys": ["a.b"]},
            {"paths": ["a..b"]},
            {"paths": [".a"]},
            {"paths": ["a."]},
            {"paths": [""]},
            {"paths": "a.b"},
            {"paths": [None]},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(RedactionError):
                    redact({"a": 1}, **kwargs)

    def test_invalid_data(self) -> None:
        with self.assertRaises(RedactionError):
            redact({1: "x"}, keys=["a"])
        with self.assertRaises(RedactionError):
            redact({"a": {"b": object()}}, keys=["zzz"])
        with self.assertRaises(RedactionError):
            redact({"a": {1, 2}}, keys=["zzz"])


if __name__ == "__main__":
    unittest.main()
