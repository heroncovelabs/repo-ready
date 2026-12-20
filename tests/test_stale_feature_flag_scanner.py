import unittest
from datetime import date, datetime

from repo_ready.stale_feature_flag_scanner import (
    REASON_EXPIRED,
    REASON_UNREFERENCED,
    StaleFlagFinding,
    StaleFlagScan,
    scanStaleFeatureFlags,
)

AS_OF = "2026-06-01"


class TestStaleFeatureFlagScanner(unittest.TestCase):
    def test_expired_and_unreferenced_flags_are_reported(self) -> None:
        records = [
            {"name": "new_checkout", "expires": "2026-05-01", "owner": "payments"},
            {"name": "dark_mode", "expires": "2026-12-31"},
            {"name": "legacy_search"},
            {"name": "beta_banner", "expires": "2026-01-01"},
        ]
        sources = {
            "app/checkout.py": 'if flag("new_checkout"):\n    run()\n',
            "app/ui.py": "theme = FLAGS.dark_mode\nif FLAGS.dark_mode:\n    pass\n",
        }
        scan = scanStaleFeatureFlags(records, sources, AS_OF)

        self.assertIsInstance(scan, StaleFlagScan)
        self.assertEqual(
            scan.findings,
            (
                StaleFlagFinding(
                    flag="beta_banner",
                    reasons=(REASON_EXPIRED, REASON_UNREFERENCED),
                    expires="2026-01-01",
                    days_overdue=151,
                    owner=None,
                    reference_count=0,
                    paths=(),
                ),
                StaleFlagFinding(
                    flag="legacy_search",
                    reasons=(REASON_UNREFERENCED,),
                    expires=None,
                    days_overdue=None,
                    owner=None,
                    reference_count=0,
                    paths=(),
                ),
                StaleFlagFinding(
                    flag="new_checkout",
                    reasons=(REASON_EXPIRED,),
                    expires="2026-05-01",
                    days_overdue=31,
                    owner="payments",
                    reference_count=1,
                    paths=("app/checkout.py",),
                ),
            ),
        )
        self.assertEqual(
            scan.summary.to_dict(),
            {
                "as_of": "2026-06-01",
                "total_flags": 4,
                "stale_flags": 3,
                "expired_flags": 2,
                "unreferenced_flags": 2,
            },
        )

    def test_live_referenced_flag_produces_no_finding(self) -> None:
        scan = scanStaleFeatureFlags(
            [{"name": "dark_mode", "expires": "2027-01-01"}],
            {"ui.js": "if (flags['dark_mode']) {}"},
            AS_OF,
        )
        self.assertEqual(scan.findings, ())
        self.assertEqual(scan.summary.stale_flags, 0)
        self.assertEqual(scan.summary.total_flags, 1)

    def test_expiry_on_as_of_date_is_not_expired(self) -> None:
        scan = scanStaleFeatureFlags(
            [{"name": "x_flag", "expires": AS_OF}], {"a.py": "x_flag"}, AS_OF
        )
        self.assertEqual(scan.findings, ())

    def test_one_day_past_expiry_is_expired(self) -> None:
        scan = scanStaleFeatureFlags(
            [{"name": "x_flag", "expires": "2026-05-31"}], {"a.py": "x_flag"}, AS_OF
        )
        self.assertEqual(scan.findings[0].reasons, (REASON_EXPIRED,))
        self.assertEqual(scan.findings[0].days_overdue, 1)

    def test_whole_token_matching(self) -> None:
        sources = {
            "a.py": "new_ui_v2 = 1\nold-new_ui = 2\nmy_new_ui = 3\n",
            "b.py": "enabled('new_ui')\n",
            "c.ts": "flags.new_ui;\n",
        }
        records = [{"name": "new_ui"}, {"name": "ui"}]
        scan = scanStaleFeatureFlags(records, sources, AS_OF)
        self.assertEqual([f.flag for f in scan.findings], ["ui"])

        new_ui_only_partial = scanStaleFeatureFlags(
            [{"name": "new_ui"}], {"a.py": sources["a.py"]}, AS_OF
        )
        self.assertEqual(
            new_ui_only_partial.findings[0].reasons, (REASON_UNREFERENCED,)
        )

    def test_matching_is_case_sensitive(self) -> None:
        scan = scanStaleFeatureFlags(
            [{"name": "DarkMode"}], {"a.py": "darkmode = True"}, AS_OF
        )
        self.assertEqual(scan.findings[0].reasons, (REASON_UNREFERENCED,))

    def test_flag_names_with_regex_characters_are_literal(self) -> None:
        scan = scanStaleFeatureFlags(
            [{"name": "checkout.v2", "expires": "2026-01-01"}],
            {"a.py": "flag('checkoutXv2')\nflag('checkout.v2')\n"},
            AS_OF,
        )
        finding = scan.findings[0]
        self.assertEqual(finding.reasons, (REASON_EXPIRED,))
        self.assertEqual(finding.reference_count, 1)

    def test_reference_counts_and_paths_are_sorted(self) -> None:
        sources = {
            "z.py": "flag('beta')\nflag('beta')\n",
            "a.py": "flag('beta')\n",
            "m.py": "nothing here\n",
        }
        scan = scanStaleFeatureFlags(
            [{"name": "beta", "expires": "2020-01-01"}], sources, AS_OF
        )
        finding = scan.findings[0]
        self.assertEqual(finding.paths, ("a.py", "z.py"))
        self.assertEqual(finding.reference_count, 3)

    def test_bytes_sources_are_decoded(self) -> None:
        scan = scanStaleFeatureFlags(
            [{"name": "beta"}], {"a.py": b"flag('beta') # \xff\n"}, AS_OF
        )
        self.assertEqual(scan.findings, ())

    def test_date_objects_are_accepted(self) -> None:
        scan = scanStaleFeatureFlags(
            [{"name": "beta", "expires": date(2026, 5, 30)}],
            {"a.py": "beta"},
            datetime(2026, 6, 1, 23, 59),
        )
        self.assertEqual(scan.findings[0].expires, "2026-05-30")
        self.assertEqual(scan.findings[0].days_overdue, 2)
        self.assertEqual(scan.summary.as_of, "2026-06-01")

    def test_empty_inputs(self) -> None:
        scan = scanStaleFeatureFlags([], {}, AS_OF)
        self.assertEqual(scan.findings, ())
        self.assertEqual(scan.summary.total_flags, 0)
        self.assertEqual(scan.summary.stale_flags, 0)

    def test_no_sources_makes_every_flag_unreferenced(self) -> None:
        scan = scanStaleFeatureFlags([{"name": "b"}, {"name": "a"}], {}, AS_OF)
        self.assertEqual([f.flag for f in scan.findings], ["a", "b"])
        self.assertEqual(scan.summary.unreferenced_flags, 2)

    def test_output_is_independent_of_input_order(self) -> None:
        records = [
            {"name": "a", "expires": "2026-01-01"},
            {"name": "b"},
            {"name": "c", "expires": "2025-01-01"},
        ]
        sources = {"x.py": "a c", "y.py": "c"}
        first = scanStaleFeatureFlags(records, sources, AS_OF)
        second = scanStaleFeatureFlags(
            list(reversed(records)), dict(reversed(list(sources.items()))), AS_OF
        )
        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_to_dict_shape(self) -> None:
        scan = scanStaleFeatureFlags(
            [{"name": "beta", "expires": "2026-05-01", "owner": "web"}],
            {"a.py": "beta"},
            AS_OF,
        )
        self.assertEqual(
            scan.to_dict(),
            {
                "findings": [
                    {
                        "flag": "beta",
                        "reasons": ["expired"],
                        "expires": "2026-05-01",
                        "days_overdue": 31,
                        "owner": "web",
                        "reference_count": 1,
                        "paths": ["a.py"],
                    }
                ],
                "summary": {
                    "as_of": "2026-06-01",
                    "total_flags": 1,
                    "stale_flags": 1,
                    "expired_flags": 1,
                    "unreferenced_flags": 0,
                },
            },
        )

    def test_generator_of_records_is_accepted(self) -> None:
        records = ({"name": name} for name in ("a", "b"))
        scan = scanStaleFeatureFlags(records, {"f.py": "a"}, AS_OF)
        self.assertEqual([f.flag for f in scan.findings], ["b"])
        self.assertEqual(scan.summary.total_flags, 2)


class TestStaleFeatureFlagScannerErrors(unittest.TestCase):
    def test_invalid_flag_records_container(self) -> None:
        for bad in ("name", {"name": "a"}, 42, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                scanStaleFeatureFlags(bad, {}, AS_OF)  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            scanStaleFeatureFlags(["a"], {}, AS_OF)  # type: ignore[list-item]

    def test_name_validation(self) -> None:
        with self.assertRaises(TypeError):
            scanStaleFeatureFlags([{"expires": "2026-01-01"}], {}, AS_OF)
        with self.assertRaises(TypeError):
            scanStaleFeatureFlags([{"name": 7}], {}, AS_OF)
        with self.assertRaises(ValueError):
            scanStaleFeatureFlags([{"name": "  "}], {}, AS_OF)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            scanStaleFeatureFlags([{"name": "a"}, {"name": " a "}], {}, AS_OF)

    def test_invalid_dates(self) -> None:
        for bad in ("2026/01/01", "2026-13-01", "20260101", "2026-01-01T00:00", ""):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    scanStaleFeatureFlags([{"name": "a", "expires": bad}], {}, AS_OF)
                with self.assertRaises(ValueError):
                    scanStaleFeatureFlags([], {}, bad)
        with self.assertRaises(TypeError):
            scanStaleFeatureFlags([{"name": "a", "expires": 20260101}], {}, AS_OF)
        with self.assertRaises(TypeError):
            scanStaleFeatureFlags([], {}, None)  # type: ignore[arg-type]

    def test_owner_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            scanStaleFeatureFlags([{"name": "a", "owner": 3}], {}, AS_OF)

    def test_source_validation(self) -> None:
        with self.assertRaises(TypeError):
            scanStaleFeatureFlags([], [("a.py", "x")], AS_OF)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scanStaleFeatureFlags([], {1: "x"}, AS_OF)  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            scanStaleFeatureFlags([], {" ": "x"}, AS_OF)
        with self.assertRaises(TypeError):
            scanStaleFeatureFlags([], {"a.py": None}, AS_OF)  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
