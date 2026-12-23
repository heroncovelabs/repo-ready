import unittest

from repo_ready.swarm_demo_validator import validate_wave_paths


class TestValidateWavePaths(unittest.TestCase):
    def test_disjoint(self) -> None:
        self.assertEqual(validate_wave_paths({"a": ["x.py"], "b": ["y.py"]}), [])

    def test_empty(self) -> None:
        self.assertEqual(validate_wave_paths({}), [])

    def test_overlap(self) -> None:
        self.assertEqual(
            validate_wave_paths({"b": ["x.py"], "a": ["x.py"]}),
            ["overlap: x.py claimed by a, b"],
        )

    def test_overlap_after_normalization(self) -> None:
        result = validate_wave_paths({"a": ["src//x.py"], "b": ["./src/./x.py"], "c": ["src\\x.py"]})
        self.assertEqual(result, ["overlap: src/x.py claimed by a, b, c"])

    def test_same_step_duplicate_ok(self) -> None:
        self.assertEqual(validate_wave_paths({"a": ["x.py", "./x.py"]}), [])

    def test_traversal(self) -> None:
        result = validate_wave_paths({"a": ["../x.py", "ok/../y.py"]})
        self.assertEqual(len(result), 2)
        self.assertTrue(all(r.startswith("path traversal") for r in result))

    def test_absolute(self) -> None:
        result = validate_wave_paths({"a": ["/etc/passwd"]})
        self.assertEqual(result, ["path traversal: a: /etc/passwd (absolute path)"])

    def test_dotdot_lookalike_ok(self) -> None:
        self.assertEqual(validate_wave_paths({"a": ["..x/y", "a..b"]}), [])

    def test_sorted_deterministic(self) -> None:
        wave = {"b": ["z", "y"], "a": ["y", "z"], "c": ["../q"]}
        result = validate_wave_paths(wave)
        self.assertEqual(result, sorted(result))
        self.assertEqual(len(result), 3)

    def test_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            validate_wave_paths({"a": "x.py"})
        with self.assertRaises(TypeError):
            validate_wave_paths({"a": [1]})


if __name__ == "__main__":
    unittest.main()
