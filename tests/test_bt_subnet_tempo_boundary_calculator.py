import unittest

from repo_ready.bt_subnet_tempo_boundary_calculator import (
    TempoError,
    blocks_until_next_epoch,
    commit_window,
    epoch_bounds,
    epoch_index,
    is_epoch_boundary,
    reveal_deadline,
)


class TestEpoch(unittest.TestCase):
    def test_index(self) -> None:
        self.assertEqual(epoch_index(0, 0, 99), 0)
        self.assertEqual(epoch_index(98, 0, 99), 0)
        self.assertEqual(epoch_index(99, 0, 99), 1)
        self.assertEqual(epoch_index(0, 3, 99), 0)
        self.assertEqual(epoch_index(96, 3, 99), 1)

    def test_blocks_until(self) -> None:
        self.assertEqual(blocks_until_next_epoch(0, 0, 99), 98)
        self.assertEqual(blocks_until_next_epoch(98, 0, 99), 0)
        self.assertEqual(blocks_until_next_epoch(99, 0, 99), 99)
        self.assertEqual(blocks_until_next_epoch(95, 3, 99), 0)

    def test_boundary(self) -> None:
        self.assertTrue(is_epoch_boundary(98, 0, 99))
        self.assertFalse(is_epoch_boundary(97, 0, 99))
        self.assertTrue(is_epoch_boundary(95, 3, 99))

    def test_bounds(self) -> None:
        b = epoch_bounds(0, 3, 99)
        self.assertEqual((b.index, b.first_block, b.last_block), (0, 0, 95))
        b = epoch_bounds(96, 3, 99)
        self.assertEqual((b.index, b.first_block, b.last_block), (1, 96, 195))
        self.assertEqual(b.length, 100)

    def test_bounds_contain_block_and_end_on_boundary(self) -> None:
        for block in range(0, 500, 7):
            b = epoch_bounds(block, 5, 49)
            self.assertLessEqual(b.first_block, block)
            self.assertGreaterEqual(b.last_block, block)
            self.assertTrue(is_epoch_boundary(b.last_block, 5, 49))


class TestCommitReveal(unittest.TestCase):
    def test_window(self) -> None:
        w = commit_window(10, 0, 99)
        self.assertEqual(w.commit_epoch, 0)
        self.assertEqual(w.reveal_epoch, 1)
        self.assertEqual((w.reveal_first_block, w.reveal_last_block), (99, 198))

    def test_reveal_period(self) -> None:
        self.assertEqual(reveal_deadline(10, 0, 99, 3), 398)
        self.assertEqual(reveal_deadline(99, 0, 99), 298)

    def test_netuid_offset(self) -> None:
        w = commit_window(10, 3, 99)
        self.assertEqual((w.reveal_first_block, w.reveal_last_block), (96, 195))

    def test_deterministic(self) -> None:
        self.assertEqual(commit_window(5, 1, 9), commit_window(5, 1, 9))


class TestInvalid(unittest.TestCase):
    def test_invalid_inputs(self) -> None:
        for args in [
            (-1, 0, 99),
            (0, -1, 99),
            (0, 0, 0),
            (0, 70000, 99),
            (0, 0, 70000),
            (True, 0, 99),
            (1.5, 0, 99),
            ("1", 0, 99),
        ]:
            with self.assertRaises(TempoError):
                epoch_index(*args)  # type: ignore[arg-type]
        with self.assertRaises(TempoError):
            commit_window(1, 0, 99, 0)
        with self.assertRaises(TempoError):
            reveal_deadline(1, 0, 99, True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
