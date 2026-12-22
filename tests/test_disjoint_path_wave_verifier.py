import unittest

from repo_ready.disjoint_path_wave_verifier import (
    WaveError,
    WaveTask,
    assign_waves,
    verify_waves,
)


class TestVerify(unittest.TestCase):
    def test_no_collision(self) -> None:
        report = verify_waves([WaveTask("a", ("x",)), WaveTask("b", ("y",))])
        self.assertEqual(report.collisionCount, 0)
        self.assertEqual(report.collisions, ())

    def test_collisions_sorted(self) -> None:
        tasks = [
            WaveTask("c", ("x", "y")),
            WaveTask("b", ("y",)),
            WaveTask("a", ("x", "y")),
        ]
        report = verify_waves(tasks)
        self.assertEqual(report.collisionCount, 3)
        self.assertEqual(report.collisions, (("a", "b"), ("a", "c"), ("b", "c")))

    def test_normalization(self) -> None:
        report = verify_waves(
            [WaveTask("a", ("./src\\m.py",)), WaveTask("b", ("src/m.py",))]
        )
        self.assertEqual(report.collisions, (("a", "b"),))

    def test_errors(self) -> None:
        with self.assertRaises(WaveError):
            WaveTask("", ("x",))
        with self.assertRaises(WaveError):
            WaveTask("a", "x")
        with self.assertRaises(WaveError):
            verify_waves([WaveTask("a", ("",))])
        with self.assertRaises(WaveError):
            verify_waves([WaveTask("a"), WaveTask("a")])
        with self.assertRaises(WaveError):
            assign_waves(["a"])  # type: ignore[list-item]


class TestAssign(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(assign_waves([]), [])

    def test_greedy_lowest_wave_and_order(self) -> None:
        tasks = [
            WaveTask("t1", ("a",)),
            WaveTask("t2", ("a",)),
            WaveTask("t3", ("b",)),
            WaveTask("t4", ("a", "b")),
            WaveTask("t5", ("c",)),
        ]
        self.assertEqual(
            assign_waves(tasks), [["t1", "t3", "t5"], ["t2"], ["t4"]]
        )

    def test_normalized_paths_conflict(self) -> None:
        tasks = [WaveTask("a", ("./x",)), WaveTask("b", ("x",))]
        self.assertEqual(assign_waves(tasks), [["a"], ["b"]])


if __name__ == "__main__":
    unittest.main()
