import unittest
from decimal import Decimal

from repo_ready.pg_ddl_wal_retention_calculator import (
    MIB,
    WalRetentionEstimate,
    WalSettings,
    estimate_wal_retention,
    render_wal_retention_markdown,
)


class TestWalSettings(unittest.TestCase):
    def test_defaults_match_postgres(self) -> None:
        s = WalSettings()
        self.assertEqual(s.checkpoint_timeout_s, 300)
        self.assertEqual(s.max_wal_size_bytes, 1024 * MIB)
        self.assertEqual(s.min_wal_size_bytes, 80 * MIB)
        self.assertEqual(s.checkpoint_completion_target, Decimal("0.9"))
        self.assertEqual(s.wal_segment_size_bytes, 16 * MIB)

    def test_normalizes_completion_target(self) -> None:
        s = WalSettings(checkpoint_completion_target="0.5")
        self.assertEqual(s.checkpoint_completion_target, Decimal("0.5"))
        self.assertIsInstance(WalSettings(checkpoint_completion_target=1).checkpoint_completion_target, Decimal)

    def test_rejects_wrong_types(self) -> None:
        for kwargs in (
            {"checkpoint_timeout_s": 300.0},
            {"checkpoint_timeout_s": True},
            {"max_wal_size_bytes": "1024"},
            {"checkpoint_completion_target": 0.9},
            {"checkpoint_completion_target": None},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                WalSettings(**kwargs)

    def test_rejects_invalid_values(self) -> None:
        for kwargs in (
            {"checkpoint_timeout_s": 29},
            {"checkpoint_timeout_s": 86401},
            {"wal_segment_size_bytes": 24 * MIB},
            {"wal_segment_size_bytes": MIB // 2},
            {"wal_segment_size_bytes": 2048 * MIB},
            {"max_wal_size_bytes": 16 * MIB},
            {"min_wal_size_bytes": 16 * MIB},
            {"min_wal_size_bytes": 2048 * MIB},
            {"wal_keep_size_bytes": -1},
            {"checkpoint_warning_s": -1},
            {"checkpoint_completion_target": "1.1"},
            {"checkpoint_completion_target": "-0.1"},
            {"checkpoint_completion_target": "NaN"},
            {"checkpoint_completion_target": "abc"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                WalSettings(**kwargs)


class TestEstimateWalRetention(unittest.TestCase):
    def test_time_triggered_checkpoints(self) -> None:
        e = estimate_wal_retention(MIB)
        self.assertEqual(e.wal_trigger_bytes, 528 * MIB)
        self.assertEqual(e.seconds_to_wal_trigger, Decimal("528.00"))
        self.assertEqual(e.trigger, "time")
        self.assertEqual(e.checkpoint_interval_s, Decimal("300.00"))
        self.assertEqual(e.checkpoints_per_hour, Decimal("12.00"))
        self.assertEqual(e.wal_per_checkpoint_bytes, 300 * MIB)
        self.assertEqual(e.wal_bytes_per_hour, 3600 * MIB)
        self.assertEqual(e.min_wal_on_disk_bytes, 288 * MIB)
        self.assertEqual(e.peak_wal_on_disk_bytes, 592 * MIB)
        self.assertEqual(e.max_time_driven_write_rate_bytes_per_s, Decimal("1845493.76"))
        self.assertFalse(e.frequent_checkpoint_warning)
        self.assertFalse(e.exceeds_max_wal_size)

    def test_wal_triggered_checkpoints_peak_at_max_wal_size(self) -> None:
        e = estimate_wal_retention(4 * MIB)
        self.assertEqual(e.trigger, "wal")
        self.assertEqual(e.checkpoint_interval_s, Decimal("132.00"))
        self.assertEqual(e.checkpoints_per_hour, Decimal("27.27"))
        self.assertEqual(e.wal_per_checkpoint_bytes, 528 * MIB)
        self.assertEqual(e.min_wal_on_disk_bytes, 496 * MIB)
        self.assertEqual(e.peak_wal_on_disk_bytes, 1024 * MIB)
        self.assertFalse(e.exceeds_max_wal_size)
        self.assertFalse(e.frequent_checkpoint_warning)

    def test_rate_at_boundary_stays_time_triggered(self) -> None:
        e = estimate_wal_retention(Decimal(528 * MIB) / 300)
        self.assertEqual(e.trigger, "time")
        self.assertEqual(e.checkpoint_interval_s, Decimal("300.00"))

    def test_zero_rate_uses_min_wal_size(self) -> None:
        e = estimate_wal_retention(0)
        self.assertIsNone(e.seconds_to_wal_trigger)
        self.assertEqual(e.trigger, "time")
        self.assertEqual(e.wal_per_checkpoint_bytes, 0)
        self.assertEqual(e.wal_bytes_per_hour, 0)
        self.assertEqual(e.min_wal_on_disk_bytes, 80 * MIB)
        self.assertEqual(e.peak_wal_on_disk_bytes, 80 * MIB)

    def test_frequent_checkpoint_warning(self) -> None:
        e = estimate_wal_retention(100 * MIB)
        self.assertEqual(e.trigger, "wal")
        self.assertEqual(e.checkpoint_interval_s, Decimal("5.28"))
        self.assertTrue(e.frequent_checkpoint_warning)
        quiet = estimate_wal_retention(100 * MIB, WalSettings(checkpoint_warning_s=0))
        self.assertFalse(quiet.frequent_checkpoint_warning)

    def test_wal_keep_size_raises_floor_beyond_max_wal_size(self) -> None:
        e = estimate_wal_retention(MIB, WalSettings(wal_keep_size_bytes=2048 * MIB))
        self.assertEqual(e.min_wal_on_disk_bytes, 2064 * MIB)
        self.assertEqual(e.peak_wal_on_disk_bytes, 2064 * MIB)
        self.assertTrue(e.exceeds_max_wal_size)

    def test_zero_completion_target_peak_exceeds_by_current_segment(self) -> None:
        e = estimate_wal_retention(100 * MIB, WalSettings(checkpoint_completion_target=0))
        self.assertEqual(e.wal_trigger_bytes, 1024 * MIB)
        self.assertEqual(e.peak_wal_on_disk_bytes, 1040 * MIB)
        self.assertTrue(e.exceeds_max_wal_size)

    def test_custom_settings(self) -> None:
        settings = WalSettings(
            checkpoint_timeout_s=900,
            max_wal_size_bytes=4096 * MIB,
            min_wal_size_bytes=1024 * MIB,
            checkpoint_completion_target="0.5",
            wal_segment_size_bytes=64 * MIB,
        )
        e = estimate_wal_retention("2097152", settings)
        # 64 segments / 1.5 -> 42 segments of 64 MiB.
        self.assertEqual(e.wal_trigger_bytes, 42 * 64 * MIB)
        self.assertEqual(e.trigger, "time")
        self.assertEqual(e.wal_per_checkpoint_bytes, 1800 * MIB)
        # 0.5 * 1800 MiB -> 960 MiB of segments + 64 MiB current segment.
        self.assertEqual(e.min_wal_on_disk_bytes, 1024 * MIB)
        # 1.5 * 1800 MiB -> 2752 MiB of segments + 64 MiB current segment.
        self.assertEqual(e.peak_wal_on_disk_bytes, 2816 * MIB)

    def test_fractional_rate_rounds_bytes_up(self) -> None:
        e = estimate_wal_retention("0.5")
        self.assertEqual(e.wal_per_checkpoint_bytes, 150)
        self.assertEqual(e.wal_bytes_per_hour, 1800)
        self.assertEqual(e.write_rate_bytes_per_s, Decimal("0.5"))

    def test_rejects_invalid_rates(self) -> None:
        for rate in (1.0, True, None, [1]):
            with self.subTest(rate=rate), self.assertRaises(TypeError):
                estimate_wal_retention(rate)
        for rate in (-1, "Infinity", "NaN", "fast"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                estimate_wal_retention(rate)

    def test_deterministic(self) -> None:
        self.assertEqual(estimate_wal_retention(3 * MIB), estimate_wal_retention(3 * MIB))
        self.assertIsInstance(estimate_wal_retention(1), WalRetentionEstimate)


class TestRenderMarkdown(unittest.TestCase):
    def test_renders_table_and_signature(self) -> None:
        text = render_wal_retention_markdown(estimate_wal_retention(MIB))
        self.assertIn("| Checkpoint trigger | time |", text)
        self.assertIn("| WAL on disk (peak) | 592.00 MiB |", text)
        self.assertIn("| Checkpoints per hour | 12.00 |", text)
        self.assertNotIn("Warnings", text)
        self.assertTrue(text.endswith("_The Ormas team_\n"))

    def test_renders_warnings(self) -> None:
        settings = WalSettings(wal_keep_size_bytes=2048 * MIB)
        text = render_wal_retention_markdown(estimate_wal_retention(100 * MIB, settings))
        self.assertIn("### Warnings", text)
        self.assertIn("checkpoint_warning", text)
        self.assertIn("wal_keep_size", text)

    def test_render_is_deterministic(self) -> None:
        e = estimate_wal_retention(4 * MIB)
        self.assertEqual(render_wal_retention_markdown(e), render_wal_retention_markdown(e))


if __name__ == "__main__":
    unittest.main()
