import unittest

from repo_ready.swarm_utils_queue_depth_forecaster import (
    QUEUE_SCOPES,
    QueueRunwayForecast,
    forecast_queue_runway,
    render_runway_summary,
)


class TestForecastQueueRunway(unittest.TestCase):
    def test_exact_multiple_of_concurrency(self) -> None:
        forecast = forecast_queue_runway(12, 4, 30)
        self.assertEqual(forecast.waves, 3)
        self.assertEqual(forecast.runway_hours, 1.5)
        self.assertEqual(forecast.cards_per_hour, 8.0)

    def test_partial_wave_rounds_up(self) -> None:
        forecast = forecast_queue_runway(13, 4, 30)
        self.assertEqual(forecast.waves, 4)
        self.assertEqual(forecast.runway_hours, 2.0)

    def test_fewer_cards_than_slots_is_one_wave(self) -> None:
        forecast = forecast_queue_runway(2, 8, 45)
        self.assertEqual(forecast.waves, 1)
        self.assertEqual(forecast.runway_hours, 0.75)

    def test_empty_queue_has_zero_runway(self) -> None:
        forecast = forecast_queue_runway(0, 3, 20)
        self.assertEqual(forecast.waves, 0)
        self.assertEqual(forecast.runway_hours, 0.0)
        self.assertEqual(forecast.cards_per_hour, 9.0)

    def test_results_are_rounded_to_two_decimals(self) -> None:
        forecast = forecast_queue_runway(10, 3, 7.5)
        self.assertEqual(forecast.waves, 4)
        self.assertEqual(forecast.runway_hours, 0.5)
        self.assertEqual(forecast.cards_per_hour, 24.0)

        forecast = forecast_queue_runway(1, 7, 20)
        self.assertEqual(forecast.runway_hours, 0.33)
        self.assertEqual(forecast.cards_per_hour, 21.0)

    def test_records_normalized_inputs(self) -> None:
        forecast = forecast_queue_runway(5, 2, 10)
        self.assertEqual(
            forecast,
            QueueRunwayForecast(
                pending_cards=5,
                concurrency=2,
                median_completion_minutes=10.0,
                waves=3,
                runway_hours=0.5,
                cards_per_hour=12.0,
            ),
        )
        self.assertIsInstance(forecast.median_completion_minutes, float)

    def test_is_deterministic(self) -> None:
        self.assertEqual(forecast_queue_runway(97, 6, 42.5), forecast_queue_runway(97, 6, 42.5))

    def test_more_concurrency_never_lengthens_runway(self) -> None:
        hours = [forecast_queue_runway(50, slots, 15).runway_hours for slots in range(1, 60)]
        self.assertEqual(hours, sorted(hours, reverse=True))

    def test_rejects_negative_pending_cards(self) -> None:
        with self.assertRaises(ValueError):
            forecast_queue_runway(-1, 2, 10)

    def test_rejects_non_positive_concurrency(self) -> None:
        for slots in (0, -3):
            with self.subTest(slots=slots), self.assertRaises(ValueError):
                forecast_queue_runway(5, slots, 10)

    def test_rejects_non_positive_or_non_finite_median(self) -> None:
        for median in (0, -5, 0.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(median=median), self.assertRaises(ValueError):
                forecast_queue_runway(5, 2, median)

    def test_rejects_wrong_types(self) -> None:
        cases = [
            (True, 2, 10),
            (5.0, 2, 10),
            ("5", 2, 10),
            (5, False, 10),
            (5, 2.0, 10),
            (5, None, 10),
            (5, 2, True),
            (5, 2, "10"),
            (5, 2, None),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(TypeError):
                forecast_queue_runway(*args)  # type: ignore[arg-type]


class TestRenderRunwaySummary(unittest.TestCase):
    def test_public_repo_summary(self) -> None:
        text = render_runway_summary(forecast_queue_runway(13, 4, 30))
        self.assertEqual(
            text,
            "\n".join(
                [
                    "Queue runway (public repo)",
                    "Pending cards: 13",
                    "Concurrency: 4",
                    "Median completion: 30.00 min",
                    "Waves remaining: 4",
                    "Throughput: 8.00 cards/hour",
                    "Runway: 2.00 hours",
                    "-- The Ormas team",
                ]
            ),
        )

    def test_private_repo_scope_label(self) -> None:
        text = render_runway_summary(forecast_queue_runway(1, 1, 60), scope="private repo")
        self.assertTrue(text.startswith("Queue runway (private repo)\n"))
        self.assertTrue(text.endswith("-- The Ormas team"))

    def test_supported_scopes(self) -> None:
        self.assertEqual(QUEUE_SCOPES, ("public repo", "private repo"))

    def test_rejects_unknown_scope(self) -> None:
        with self.assertRaises(ValueError):
            render_runway_summary(forecast_queue_runway(1, 1, 60), scope="internal")


if __name__ == "__main__":
    unittest.main()
