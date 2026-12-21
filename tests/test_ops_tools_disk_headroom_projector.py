import json
import unittest

from repo_ready.ops_tools_disk_headroom_projector import (
    SIGNATURE,
    STATUSES,
    HeadroomProjection,
    format_projection,
    project_disk_headroom,
)


class TestProjection(unittest.TestCase):
    def test_linear_growth_projects_days_until_full(self) -> None:
        projection = project_disk_headroom([100, 110, 120, 130], 200)
        self.assertEqual(projection.growth_per_day, 10.0)
        self.assertEqual(projection.headroom, 70.0)
        self.assertEqual(projection.days_until_full, 7.0)
        self.assertEqual(projection.saturation_day, 10)
        self.assertEqual(projection.samples_used, 4)
        self.assertEqual(projection.utilisation, 65.0)

    def test_fractional_days_round_and_saturation_day_rounds_up(self) -> None:
        projection = project_disk_headroom([0, 3, 6], 100)
        self.assertEqual(projection.days_until_full, 31.33)
        self.assertEqual(projection.saturation_day, 2 + 32)

    def test_least_squares_smooths_noisy_samples(self) -> None:
        projection = project_disk_headroom([10, 30, 20, 40], 1000)
        # Slope of the least-squares fit, not (40 - 10) / 3.
        self.assertEqual(projection.growth_per_day, 8.0)
        self.assertEqual(projection.days_until_full, 120.0)

    def test_flat_usage_is_stable(self) -> None:
        projection = project_disk_headroom([50, 50, 50], 100)
        self.assertEqual(projection.status, "stable")
        self.assertIsNone(projection.days_until_full)
        self.assertIsNone(projection.saturation_day)

    def test_shrinking_usage_is_stable(self) -> None:
        projection = project_disk_headroom([90, 70, 50], 100)
        self.assertEqual(projection.growth_per_day, -20.0)
        self.assertEqual(projection.status, "stable")
        self.assertIsNone(projection.days_until_full)

    def test_full_disk_is_saturated(self) -> None:
        projection = project_disk_headroom([90, 100], 100)
        self.assertEqual(projection.status, "saturated")
        self.assertEqual(projection.days_until_full, 0.0)
        self.assertEqual(projection.saturation_day, 1)
        self.assertEqual(projection.headroom, 0.0)

    def test_over_capacity_is_saturated_even_when_shrinking(self) -> None:
        projection = project_disk_headroom([130, 120], 100)
        self.assertEqual(projection.status, "saturated")
        self.assertEqual(projection.headroom, 0.0)
        self.assertEqual(projection.utilisation, 120.0)

    def test_status_bands(self) -> None:
        self.assertEqual(project_disk_headroom([0, 10], 80).status, "critical")
        self.assertEqual(project_disk_headroom([0, 10], 300).status, "warning")
        self.assertEqual(project_disk_headroom([0, 10], 1000).status, "ok")

    def test_band_edges_are_inclusive(self) -> None:
        self.assertEqual(project_disk_headroom([0, 10], 80).days_until_full, 7.0)
        self.assertEqual(project_disk_headroom([0, 10], 80).status, "critical")
        self.assertEqual(project_disk_headroom([0, 10], 310).status, "warning")

    def test_custom_bands(self) -> None:
        projection = project_disk_headroom([0, 10], 1000, critical_days=100, warning_days=200)
        self.assertEqual(projection.status, "critical")

    def test_accepts_tuple_and_float_samples(self) -> None:
        projection = project_disk_headroom((1.5, 2.5), 10.5)
        self.assertEqual(projection.days_until_full, 8.0)

    def test_status_is_known(self) -> None:
        for samples in ([0, 1], [1, 1], [5, 5]):
            self.assertIn(project_disk_headroom(samples, 5).status, STATUSES)

    def test_deterministic(self) -> None:
        samples = [100, 125, 140, 170, 190]
        first = project_disk_headroom(samples, 500)
        second = project_disk_headroom(list(samples), 500)
        self.assertEqual(first, second)
        self.assertEqual(samples, [100, 125, 140, 170, 190])

    def test_to_dict_is_json_serializable(self) -> None:
        data = project_disk_headroom([100, 110, 120, 130], 200).to_dict()
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertEqual(data["status"], "critical")
        self.assertEqual(data["days_until_full"], 7.0)
        self.assertEqual(data["utilisation"], 65.0)


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_sequence_samples(self) -> None:
        for samples in ("100,200", b"12", 5, None, {1: 2}, iter([1, 2])):
            with self.assertRaises(TypeError):
                project_disk_headroom(samples, 100)  # type: ignore[arg-type]

    def test_rejects_too_few_samples(self) -> None:
        for samples in ([], [10]):
            with self.assertRaises(ValueError):
                project_disk_headroom(samples, 100)

    def test_rejects_non_numeric_samples(self) -> None:
        for bad in ("10", None, True, [1]):
            with self.assertRaises(TypeError):
                project_disk_headroom([1, bad], 100)  # type: ignore[list-item]

    def test_rejects_negative_or_non_finite_samples(self) -> None:
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                project_disk_headroom([1, bad], 100)

    def test_rejects_bad_capacity(self) -> None:
        for bad in (0, -5, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                project_disk_headroom([1, 2], bad)
        for bad in ("100", None, False):
            with self.assertRaises(TypeError):
                project_disk_headroom([1, 2], bad)  # type: ignore[arg-type]

    def test_rejects_bad_bands(self) -> None:
        with self.assertRaises(ValueError):
            project_disk_headroom([1, 2], 100, critical_days=-1)
        with self.assertRaises(ValueError):
            project_disk_headroom([1, 2], 100, critical_days=10, warning_days=5)
        with self.assertRaises(TypeError):
            project_disk_headroom([1, 2], 100, warning_days="30")  # type: ignore[arg-type]


class TestFormatProjection(unittest.TestCase):
    def test_growing_report_is_signed(self) -> None:
        projection = project_disk_headroom([100, 110, 120, 130], 200)
        text = format_projection(projection, label="public repo runner")
        self.assertEqual(
            text,
            "Disk headroom for public repo runner: critical\n"
            "Used 130 of 200 (65.00%)\n"
            "Growth 10 per day; full in 7.00 days (day 10)\n"
            "-- The Ormas team",
        )
        self.assertTrue(text.endswith(SIGNATURE))

    def test_stable_report(self) -> None:
        projection = project_disk_headroom([40, 40], 100)
        text = format_projection(projection, label="private repo cache")
        self.assertIn("private repo cache: stable", text)
        self.assertIn("no saturation projected", text)

    def test_rejects_blank_label(self) -> None:
        projection = project_disk_headroom([1, 2], 10)
        for label in ("", "   ", None):
            with self.assertRaises(ValueError):
                format_projection(projection, label=label)  # type: ignore[arg-type]

    def test_projection_is_frozen(self) -> None:
        projection = project_disk_headroom([1, 2], 10)
        self.assertIsInstance(projection, HeadroomProjection)
        with self.assertRaises(AttributeError):
            projection.status = "ok"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
