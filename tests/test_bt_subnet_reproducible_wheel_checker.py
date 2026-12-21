import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from repo_ready.bt_subnet_reproducible_wheel_checker import (
    SIGNATURE,
    WheelBuild,
    WheelCheckError,
    check_reproducible_wheels,
    epoch_to_zip_timestamp,
    format_report,
    parse_source_date_epoch,
    read_wheel,
)

EPOCH = 1700000000  # 2023-11-14T22:13:20Z
STAMP = (2023, 11, 14, 22, 13, 20)
MEMBERS = {
    "demo/__init__.py": b"VALUE = 1\n",
    "demo-1.0.dist-info/METADATA": b"Name: demo\nVersion: 1.0\n",
    "demo-1.0.dist-info/RECORD": b"",
}


def make_wheel(
    members: dict[str, bytes] = MEMBERS,
    stamps: dict[str, tuple[int, ...]] | None = None,
    default: tuple[int, ...] = STAMP,
) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            stamp = (stamps or {}).get(name, default)
            archive.writestr(zipfile.ZipInfo(name, date_time=stamp), data)
    return buffer.getvalue()


class TestParseSourceDateEpoch(unittest.TestCase):
    def test_accepts_int_and_digit_strings(self) -> None:
        self.assertEqual(parse_source_date_epoch(EPOCH), EPOCH)
        self.assertEqual(parse_source_date_epoch(str(EPOCH)), EPOCH)
        self.assertEqual(parse_source_date_epoch(" 0\n"), 0)

    def test_rejects_invalid_values(self) -> None:
        for value in ("", "abc", "-5", "1.5", "1e9", "١٢", -1, True, 1.0, None):
            with self.subTest(value=value), self.assertRaises(WheelCheckError):
                parse_source_date_epoch(value)  # type: ignore[arg-type]


class TestEpochToZipTimestamp(unittest.TestCase):
    def test_converts_in_utc(self) -> None:
        self.assertEqual(epoch_to_zip_timestamp(EPOCH), STAMP)
        self.assertEqual(epoch_to_zip_timestamp(str(EPOCH)), STAMP)

    def test_rounds_down_to_even_second(self) -> None:
        self.assertEqual(epoch_to_zip_timestamp(EPOCH + 1), STAMP)
        self.assertEqual(epoch_to_zip_timestamp(EPOCH + 2), (2023, 11, 14, 22, 13, 22))

    def test_clamps_to_zip_minimum(self) -> None:
        self.assertEqual(epoch_to_zip_timestamp(0), (1980, 1, 1, 0, 0, 0))
        self.assertEqual(epoch_to_zip_timestamp(315532800), (1980, 1, 1, 0, 0, 0))

    def test_rejects_out_of_range(self) -> None:
        for value in (4354819200, 10**20):  # 2108-01-01, far future
            with self.subTest(value=value), self.assertRaises(WheelCheckError):
                epoch_to_zip_timestamp(value)


class TestReadWheel(unittest.TestCase):
    def test_reads_digest_members_and_timestamps(self) -> None:
        data = make_wheel()
        build = read_wheel(data)
        self.assertEqual(build.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(build.members, tuple(MEMBERS))
        self.assertEqual(build.timestamps, (STAMP,))
        self.assertEqual(build.timestamp, STAMP)

    def test_mixed_timestamps_have_no_shared_timestamp(self) -> None:
        later = (2024, 1, 1, 0, 0, 0)
        build = read_wheel(make_wheel(stamps={"demo/__init__.py": later}))
        self.assertEqual(build.timestamps, (STAMP, later))
        self.assertIsNone(build.timestamp)

    def test_reads_from_path_and_bytearray(self) -> None:
        data = make_wheel()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo-1.0-py3-none-any.whl"
            path.write_bytes(data)
            self.assertEqual(read_wheel(path), read_wheel(bytearray(data)))

    def test_rejects_invalid_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.whl"
            cases = {
                "not zip": b"not a wheel",
                "empty bytes": b"",
                "empty zip": make_wheel(members={}),
                "missing path": missing,
                "directory": Path(tmp),
                "str path": str(missing),
            }
            for name, source in cases.items():
                with self.subTest(name), self.assertRaises(WheelCheckError) as ctx:
                    read_wheel(source, "wheel_x")  # type: ignore[arg-type]
                self.assertIn("wheel_x", str(ctx.exception))


class TestCheckReproducibleWheels(unittest.TestCase):
    def test_identical_builds_are_reproducible(self) -> None:
        report = check_reproducible_wheels(make_wheel(), make_wheel(), EPOCH)
        self.assertTrue(report.reproducible)
        self.assertTrue(report.digests_match)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.expected_timestamp, STAMP)

    def test_epoch_is_optional(self) -> None:
        report = check_reproducible_wheels(make_wheel(), make_wheel())
        self.assertTrue(report.reproducible)
        self.assertIsNone(report.expected_timestamp)

    def test_content_difference_changes_digest(self) -> None:
        changed = dict(MEMBERS, **{"demo/__init__.py": b"VALUE = 2\n"})
        report = check_reproducible_wheels(make_wheel(), make_wheel(changed), EPOCH)
        self.assertFalse(report.digests_match)
        self.assertEqual(len(report.issues), 1)
        self.assertTrue(report.issues[0].startswith("SHA-256 digests differ"))

    def test_member_order_difference(self) -> None:
        reordered = dict(reversed(list(MEMBERS.items())))
        report = check_reproducible_wheels(make_wheel(), make_wheel(reordered))
        self.assertEqual(
            report.issues[1:], ("member lists differ in names or order",)
        )

    def test_timestamps_differ_between_builds(self) -> None:
        other = (2023, 11, 15, 0, 0, 0)
        report = check_reproducible_wheels(make_wheel(), make_wheel(default=other))
        self.assertEqual(
            report.issues[1:],
            (
                "member timestamps differ: wheel_a 2023-11-14T22:13:20Z,"
                " wheel_b 2023-11-15T00:00:00Z",
            ),
        )

    def test_mixed_timestamps_within_one_wheel(self) -> None:
        stamps = {"demo/__init__.py": (2024, 1, 1, 0, 0, 0)}
        report = check_reproducible_wheels(make_wheel(), make_wheel(stamps=stamps), EPOCH)
        self.assertEqual(
            report.issues[1:],
            (
                "wheel_b has 2 distinct member timestamps;"
                " SOURCE_DATE_EPOCH was not applied consistently",
            ),
        )

    def test_both_builds_ignore_source_date_epoch(self) -> None:
        report = check_reproducible_wheels(make_wheel(), make_wheel(), EPOCH + 60)
        self.assertTrue(report.digests_match)
        self.assertEqual(
            report.issues,
            tuple(
                f"{label} timestamp 2023-11-14T22:13:20Z does not match"
                " SOURCE_DATE_EPOCH 2023-11-14T22:14:20Z"
                for label in ("wheel_a", "wheel_b")
            ),
        )

    def test_invalid_epoch_is_rejected_before_reading(self) -> None:
        with self.assertRaises(WheelCheckError) as ctx:
            check_reproducible_wheels(b"bad", b"bad", "yesterday")
        self.assertIn("source_date_epoch", str(ctx.exception))

    def test_invalid_wheel_names_argument(self) -> None:
        with self.assertRaises(WheelCheckError) as ctx:
            check_reproducible_wheels(make_wheel(), b"bad")
        self.assertIn("wheel_b", str(ctx.exception))

    def test_report_is_deterministic(self) -> None:
        stamps = {"demo/__init__.py": (2024, 1, 1, 0, 0, 0)}
        first = check_reproducible_wheels(make_wheel(), make_wheel(stamps=stamps), EPOCH)
        second = check_reproducible_wheels(make_wheel(), make_wheel(stamps=stamps), EPOCH)
        self.assertEqual(first, second)
        self.assertEqual(format_report(first), format_report(second))


class TestFormatReport(unittest.TestCase):
    def test_reproducible_report(self) -> None:
        data = make_wheel()
        digest = hashlib.sha256(data).hexdigest()
        text = format_report(check_reproducible_wheels(data, data, EPOCH))
        self.assertEqual(
            text,
            "Graded wheel reproducibility check: reproducible\n"
            f"wheel_a sha256: {digest}\n"
            f"wheel_b sha256: {digest}\n"
            "SOURCE_DATE_EPOCH: 2023-11-14T22:13:20Z\n"
            f"-- {SIGNATURE}\n",
        )
        self.assertEqual(SIGNATURE, "The Ormas team")

    def test_failing_report_lists_issues(self) -> None:
        report = check_reproducible_wheels(make_wheel(), make_wheel(), EPOCH + 60)
        lines = format_report(report).splitlines()
        self.assertEqual(lines[0], "Graded wheel reproducibility check: NOT reproducible")
        self.assertEqual([line for line in lines if line.startswith("- ")], [
            f"- {issue}" for issue in report.issues
        ])
        self.assertEqual(lines[-1], "-- The Ormas team")

    def test_report_without_epoch_omits_line(self) -> None:
        text = format_report(check_reproducible_wheels(make_wheel(), make_wheel()))
        self.assertNotIn("SOURCE_DATE_EPOCH", text)


class TestWheelBuild(unittest.TestCase):
    def test_timestamp_property(self) -> None:
        self.assertEqual(WheelBuild("x", ("a",), (STAMP,)).timestamp, STAMP)
        self.assertIsNone(WheelBuild("x", ("a",), ()).timestamp)


if __name__ == "__main__":
    unittest.main()
