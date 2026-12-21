import json
import unittest
from decimal import Decimal

from repo_ready.bot_bridge_spend_ceiling_validator import (
    MAX_SAFE_JSON_INTEGER,
    SpendCeiling,
    SpendCeilingError,
    load_spend_ceiling,
    validate_spend_ceiling,
)


class TestValidateSpendCeiling(unittest.TestCase):
    def test_accepts_string_decimal(self) -> None:
        ceiling = validate_spend_ceiling("12.34")
        self.assertEqual(
            ceiling, SpendCeiling(amount=Decimal("12.34"), minor_units=1234, places=2)
        )
        self.assertEqual(ceiling.to_json(), "12.34")

    def test_accepts_int_decimal_and_float(self) -> None:
        self.assertEqual(validate_spend_ceiling(5).minor_units, 500)
        self.assertEqual(validate_spend_ceiling(Decimal("0.01")).minor_units, 1)
        self.assertEqual(validate_spend_ceiling(0.1).amount, Decimal("0.1"))

    def test_canonicalizes_trailing_zeros_and_exponents(self) -> None:
        self.assertEqual(validate_spend_ceiling("1.500").to_json(), "1.5")
        self.assertEqual(validate_spend_ceiling("1e2").to_json(), "100")
        self.assertEqual(validate_spend_ceiling("1.0E+1").minor_units, 1000)
        self.assertEqual(validate_spend_ceiling("150e-2").amount, Decimal("1.5"))
        self.assertEqual(
            validate_spend_ceiling("2.50"), validate_spend_ceiling(Decimal("2.5"))
        )

    def test_to_json_round_trips_through_json_float(self) -> None:
        for text in ("0.01", "7", "1234567.89", "92233720368.54"):
            ceiling = validate_spend_ceiling(text)
            decoded = json.loads(ceiling.to_json())
            self.assertEqual(Decimal(repr(float(decoded))), ceiling.amount)

    def test_rejects_non_finite(self) -> None:
        for value in ("NaN", "Infinity", float("nan"), float("inf"), Decimal("-Infinity")):
            with self.subTest(value=value), self.assertRaises(SpendCeilingError):
                validate_spend_ceiling(value)

    def test_rejects_zero_and_negative(self) -> None:
        for value in (0, "0", "0.00", "-0", "-1.5", -3, Decimal("-0.01"), -0.0):
            with self.subTest(value=value), self.assertRaises(SpendCeilingError):
                validate_spend_ceiling(value)

    def test_rejects_non_json_number_strings(self) -> None:
        for value in ("", " 1", "1 ", "+1", "01", "1.", ".5", "1,00", "0x10", "1_000", "ten"):
            with self.subTest(value=value), self.assertRaises(SpendCeilingError):
                validate_spend_ceiling(value)

    def test_rejects_unsupported_types(self) -> None:
        for value in (True, False, None, [1], {"amount": 1}, b"1"):
            with self.subTest(value=value), self.assertRaises(SpendCeilingError):
                validate_spend_ceiling(value)  # type: ignore[arg-type]

    def test_rejects_excess_decimal_places(self) -> None:
        with self.assertRaisesRegex(SpendCeilingError, "decimal place"):
            validate_spend_ceiling("1.005")
        with self.assertRaises(SpendCeilingError):
            validate_spend_ceiling(0.001)
        with self.assertRaises(SpendCeilingError):
            validate_spend_ceiling("1.5", max_places=0)

    def test_custom_places(self) -> None:
        ceiling = validate_spend_ceiling("0.0001", max_places=4)
        self.assertEqual((ceiling.minor_units, ceiling.places), (1, 4))
        self.assertEqual(validate_spend_ceiling("3", max_places=0).minor_units, 3)

    def test_rejects_invalid_max_places(self) -> None:
        for places in (-1, 9, True, 2.0, "2"):
            with self.subTest(places=places), self.assertRaises(SpendCeilingError):
                validate_spend_ceiling("1", max_places=places)  # type: ignore[arg-type]

    def test_safe_integer_bound(self) -> None:
        ceiling = validate_spend_ceiling(MAX_SAFE_JSON_INTEGER, max_places=0)
        self.assertEqual(ceiling.minor_units, MAX_SAFE_JSON_INTEGER)
        with self.assertRaisesRegex(SpendCeilingError, "safe JSON integer"):
            validate_spend_ceiling(MAX_SAFE_JSON_INTEGER + 1, max_places=0)
        with self.assertRaisesRegex(SpendCeilingError, "safe JSON integer"):
            validate_spend_ceiling("90071992547409.92")
        with self.assertRaisesRegex(SpendCeilingError, "safe JSON integer"):
            validate_spend_ceiling("1e999999")

    def test_rejects_values_that_do_not_round_trip_exactly(self) -> None:
        with self.assertRaisesRegex(SpendCeilingError, "round trip"):
            validate_spend_ceiling("90071992547409.01")

    def test_maximum(self) -> None:
        self.assertEqual(validate_spend_ceiling("10", maximum="10.00").to_json(), "10")
        with self.assertRaisesRegex(SpendCeilingError, "exceeds maximum 10"):
            validate_spend_ceiling("10.01", maximum=10)
        with self.assertRaisesRegex(SpendCeilingError, "maximum"):
            validate_spend_ceiling("1", maximum="NaN")

    def test_deterministic(self) -> None:
        results = {validate_spend_ceiling("42.10") for _ in range(5)}
        self.assertEqual(len(results), 1)


class TestLoadSpendCeiling(unittest.TestCase):
    def test_loads_public_repo_dispatch(self) -> None:
        document = json.dumps(
            {"job": "public repo lint fix", "tier": "Graded", "spend_ceiling": 25}
        )
        self.assertEqual(load_spend_ceiling(document).minor_units, 2500)

    def test_loads_fraction_exactly(self) -> None:
        document = '{"job": "private repo upgrade", "spend_ceiling": 19.99}'
        self.assertEqual(load_spend_ceiling(document).amount, Decimal("19.99"))

    def test_custom_key_and_maximum(self) -> None:
        document = '{"ceiling": 3.5}'
        self.assertEqual(load_spend_ceiling(document, key="ceiling").to_json(), "3.5")
        with self.assertRaises(SpendCeilingError):
            load_spend_ceiling(document, key="ceiling", maximum="3")

    def test_rejects_long_fraction_without_float_rounding(self) -> None:
        with self.assertRaisesRegex(SpendCeilingError, "decimal place"):
            load_spend_ceiling('{"spend_ceiling": 1.0000000000000000001}')

    def test_rejects_invalid_documents(self) -> None:
        cases = {
            "not json": "{",
            "non-finite": '{"spend_ceiling": NaN}',
            "infinity": '{"spend_ceiling": -Infinity}',
            "duplicate": '{"spend_ceiling": 1, "spend_ceiling": 2}',
            "not object": "[1]",
            "missing": '{"ceiling": 1}',
            "string value": '{"spend_ceiling": "1"}',
            "bool value": '{"spend_ceiling": true}',
            "null value": '{"spend_ceiling": null}',
            "negative": '{"spend_ceiling": -1}',
            "huge exponent": '{"spend_ceiling": 1e99999999999999999999}',
        }
        for name, document in cases.items():
            with self.subTest(case=name), self.assertRaises(SpendCeilingError):
                load_spend_ceiling(document)

    def test_rejects_non_string_document(self) -> None:
        with self.assertRaises(SpendCeilingError):
            load_spend_ceiling(b'{"spend_ceiling": 1}')  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
