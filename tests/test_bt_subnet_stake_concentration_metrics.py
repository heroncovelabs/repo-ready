import unittest
from decimal import Decimal

from repo_ready.bt_subnet_stake_concentration_metrics import (
    ConcentrationMetrics,
    StakeSnapshot,
    compute_concentration,
    compute_concentration_series,
)


def _metrics(stakes: dict[str, object], threshold: str = "0.5", block: int = 100) -> ConcentrationMetrics:
    return compute_concentration(StakeSnapshot(block=block, stakes=stakes), threshold)  # type: ignore[arg-type]


class TestComputeConcentration(unittest.TestCase):
    def test_equal_stakes_are_fully_decentralized(self) -> None:
        result = _metrics({"vali-a": 25, "vali-b": 25, "vali-c": 25, "vali-d": 25})
        self.assertEqual(result.total_stake, Decimal(100))
        self.assertEqual(result.active_validators, 4)
        self.assertEqual(result.herfindahl, Decimal("0.250000"))
        self.assertEqual(result.normalized_herfindahl, Decimal("0.000000"))
        self.assertEqual(result.effective_validators, Decimal("4.000000"))
        self.assertEqual(result.top_share, Decimal("0.250000"))
        # Two validators hold exactly half, which does not strictly exceed it.
        self.assertEqual(result.nakamoto_coefficient, 3)

    def test_single_validator_is_fully_concentrated(self) -> None:
        result = _metrics({"vali-a": 7})
        self.assertEqual(result.herfindahl, Decimal("1.000000"))
        self.assertEqual(result.normalized_herfindahl, Decimal("1.000000"))
        self.assertEqual(result.effective_validators, Decimal("1.000000"))
        self.assertEqual(result.top_share, Decimal("1.000000"))
        self.assertEqual(result.nakamoto_coefficient, 1)

    def test_skewed_stakes(self) -> None:
        result = _metrics({"vali-a": 50, "vali-b": 30, "vali-c": 20})
        self.assertEqual(result.herfindahl, Decimal("0.380000"))
        self.assertEqual(result.normalized_herfindahl, Decimal("0.070000"))
        self.assertEqual(result.effective_validators, Decimal("2.631579"))
        self.assertEqual(result.top_share, Decimal("0.500000"))
        self.assertEqual(result.nakamoto_coefficient, 2)

    def test_majority_holder_has_nakamoto_one(self) -> None:
        result = _metrics({"vali-a": 51, "vali-b": 49})
        self.assertEqual(result.nakamoto_coefficient, 1)

    def test_ratios_round_half_up_to_six_places(self) -> None:
        result = _metrics({"vali-a": 1, "vali-b": 1, "vali-c": 1})
        self.assertEqual(result.herfindahl, Decimal("0.333333"))
        self.assertEqual(result.top_share, Decimal("0.333333"))
        self.assertEqual(result.effective_validators, Decimal("3.000000"))

    def test_decimal_and_string_stakes(self) -> None:
        result = _metrics({"vali-a": "1.5", "vali-b": Decimal("0.5")})
        self.assertEqual(result.total_stake, Decimal("2.0"))
        self.assertEqual(result.herfindahl, Decimal("0.625000"))
        self.assertEqual(result.effective_validators, Decimal("1.600000"))

    def test_zero_stake_validators_are_excluded_from_active_set(self) -> None:
        result = _metrics({"vali-a": 10, "vali-b": 10, "vali-c": 0})
        self.assertEqual(result.active_validators, 2)
        self.assertEqual(result.zero_stake_validators, 1)
        self.assertEqual(result.herfindahl, Decimal("0.500000"))
        self.assertEqual(result.normalized_herfindahl, Decimal("0.000000"))

    def test_custom_threshold(self) -> None:
        stakes = {"vali-a": 50, "vali-b": 30, "vali-c": 20}
        self.assertEqual(_metrics(stakes, threshold="0.33").nakamoto_coefficient, 1)
        self.assertEqual(_metrics(stakes, threshold="0.8").nakamoto_coefficient, 3)
        result = _metrics(stakes, threshold="0.66")
        self.assertEqual(result.nakamoto_coefficient, 2)
        self.assertEqual(result.nakamoto_threshold, Decimal("0.66"))

    def test_input_order_does_not_change_result(self) -> None:
        forward = _metrics({"vali-a": 5, "vali-b": 3, "vali-c": 2})
        backward = _metrics({"vali-c": 2, "vali-b": 3, "vali-a": 5})
        self.assertEqual(forward, backward)

    def test_snapshot_normalizes_and_sorts_stakes(self) -> None:
        snapshot = StakeSnapshot(block=1, stakes={"vali-b": "2", "vali-a": 1})
        self.assertEqual(snapshot.stakes, {"vali-a": Decimal(1), "vali-b": Decimal(2)})
        self.assertEqual(list(snapshot.stakes), ["vali-a", "vali-b"])

    def test_to_dict(self) -> None:
        result = _metrics({"vali-a": 3, "vali-b": 1}, block=42)
        self.assertEqual(
            result.to_dict(),
            {
                "block": 42,
                "total_stake": "4",
                "active_validators": 2,
                "zero_stake_validators": 0,
                "herfindahl": "0.625000",
                "normalized_herfindahl": "0.250000",
                "effective_validators": "1.600000",
                "top_share": "0.750000",
                "nakamoto_coefficient": 1,
                "nakamoto_threshold": "0.5",
            },
        )


class TestInvalidInput(unittest.TestCase):
    def test_rejects_float_and_bool_stakes(self) -> None:
        for stake in (1.5, True):
            with self.subTest(stake=stake), self.assertRaises(TypeError):
                StakeSnapshot(block=1, stakes={"vali-a": stake})  # type: ignore[dict-item]

    def test_rejects_bad_stake_values(self) -> None:
        for stake in (-1, "abc", "NaN", "Infinity", Decimal("-0.1")):
            with self.subTest(stake=stake), self.assertRaises(ValueError):
                StakeSnapshot(block=1, stakes={"vali-a": stake})

    def test_rejects_bad_validator_ids(self) -> None:
        for validator in ("", "   ", 7):
            with self.subTest(validator=validator), self.assertRaises(ValueError):
                StakeSnapshot(block=1, stakes={validator: 1})  # type: ignore[dict-item]

    def test_rejects_empty_or_non_mapping_stakes(self) -> None:
        with self.assertRaises(ValueError):
            StakeSnapshot(block=1, stakes={})
        with self.assertRaises(TypeError):
            StakeSnapshot(block=1, stakes=[("vali-a", 1)])  # type: ignore[arg-type]

    def test_rejects_bad_block(self) -> None:
        with self.assertRaises(ValueError):
            StakeSnapshot(block=-1, stakes={"vali-a": 1})
        for block in (True, 1.0, "1"):
            with self.subTest(block=block), self.assertRaises(TypeError):
                StakeSnapshot(block=block, stakes={"vali-a": 1})  # type: ignore[arg-type]

    def test_rejects_zero_total_stake(self) -> None:
        snapshot = StakeSnapshot(block=9, stakes={"vali-a": 0, "vali-b": "0.0"})
        with self.assertRaisesRegex(ValueError, "block 9"):
            compute_concentration(snapshot)

    def test_rejects_bad_threshold(self) -> None:
        snapshot = StakeSnapshot(block=1, stakes={"vali-a": 1})
        for threshold in ("0", "1", "-0.1", "1.5"):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                compute_concentration(snapshot, threshold)
        with self.assertRaises(TypeError):
            compute_concentration(snapshot, 0.5)  # type: ignore[arg-type]

    def test_rejects_non_snapshot(self) -> None:
        with self.assertRaises(TypeError):
            compute_concentration({"vali-a": 1})  # type: ignore[arg-type]


class TestComputeConcentrationSeries(unittest.TestCase):
    def test_orders_by_block(self) -> None:
        series = compute_concentration_series(
            [
                StakeSnapshot(block=300, stakes={"vali-a": 9, "vali-b": 1}),
                StakeSnapshot(block=100, stakes={"vali-a": 1, "vali-b": 1}),
                StakeSnapshot(block=200, stakes={"vali-a": 3, "vali-b": 1}),
            ]
        )
        self.assertEqual([m.block for m in series], [100, 200, 300])
        self.assertEqual(
            [m.herfindahl for m in series],
            [Decimal("0.500000"), Decimal("0.625000"), Decimal("0.820000")],
        )

    def test_passes_threshold_through(self) -> None:
        series = compute_concentration_series(
            [StakeSnapshot(block=1, stakes={"vali-a": 50, "vali-b": 30, "vali-c": 20})],
            threshold="0.33",
        )
        self.assertEqual(series[0].nakamoto_coefficient, 1)

    def test_empty_series(self) -> None:
        self.assertEqual(compute_concentration_series([]), ())

    def test_rejects_duplicate_blocks(self) -> None:
        snapshots = [
            StakeSnapshot(block=5, stakes={"vali-a": 1}),
            StakeSnapshot(block=5, stakes={"vali-b": 1}),
        ]
        with self.assertRaisesRegex(ValueError, "duplicate snapshot for block 5"):
            compute_concentration_series(snapshots)


if __name__ == "__main__":
    unittest.main()
