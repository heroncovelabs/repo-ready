import unittest

from repo_ready.http_cache_validator_d27o9a_174 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParsing(unittest.TestCase):
    def test_none_and_blank_are_empty(self) -> None:
        for header in [None, "", "   ", " , ,"]:
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.flags, frozenset())
                self.assertEqual(cc.malformed, ())

    def test_numeric_directives_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=60, S-MAXAGE=120, Stale-While-Revalidate=30")
        self.assertEqual((cc.max_age, cc.s_maxage, cc.stale_while_revalidate), (60, 120, 30))

    def test_flags_case_insensitive(self) -> None:
        cc = parse_cache_control("NO-Cache, No-Store, PUBLIC, Immutable, Private")
        self.assertEqual(cc.flags, frozenset({"no-cache", "no-store", "public", "immutable", "private"}))
        self.assertTrue(cc.has("No-Store"))

    def test_quoted_private_argument_accepted(self) -> None:
        cc = parse_cache_control('private="Set-Cookie", max-age=5')
        self.assertTrue(cc.has("private"))
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, ())

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, foo")
        self.assertEqual(cc, CacheControl())

    def test_negative_age_is_malformed_not_crash(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=10")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.s_maxage, 10)
        self.assertEqual(cc.malformed, ("max-age=-1",))

    def test_non_integer_age_is_malformed(self) -> None:
        for header in ["max-age=1.5", "max-age=abc", "max-age=", "max-age", "max-age=+5", "max-age=1 2"]:
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, (header,))

    def test_repeated_same_value_is_fine(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, ())

    def test_repeated_conflicting_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=6")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age=6",))

    def test_non_string_header_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(b"max-age=1")  # type: ignore[arg-type]

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("0042"), 42)
        for value in ["", "-1", "1.0", " 1", "x"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        with self.assertRaises(TypeError):
            parse_delta_seconds(5)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_alone_for_private_cache_is_ignored(self) -> None:
        cc = parse_cache_control("s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_zero_lifetime_without_directives(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            freshness_lifetime({"max-age": 1}, shared=True)  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_age_from_resident_time(self) -> None:
        # Date=100, request at 100, response at 100 (no delay), now 130 -> 30s old.
        self.assertEqual(current_age(None, 100, 100, 100, 130), 30)

    def test_age_header_counts(self) -> None:
        self.assertEqual(current_age("20", 100, 100, 100, 100), 20)

    def test_malformed_age_header_ignored(self) -> None:
        for raw in ["-5", "abc", "1.5", "", " "]:
            with self.subTest(raw=raw):
                self.assertEqual(current_age(raw, 100, 100, 100, 110), 10)

    def test_apparent_age_uses_date_skew(self) -> None:
        # Response Date is 50s before response arrival: apparent age 50.
        self.assertEqual(current_age(None, 50, 100, 100, 100), 50)

    def test_response_delay_adds_to_age_header(self) -> None:
        # request at 100, response at 110: delay 10; Age=5 -> corrected 15.
        self.assertEqual(current_age("5", 110, 100, 110, 110), 15)

    def test_invalid_ordering_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(None, 0, 10, 5, 20)
        with self.assertRaises(ValueError):
            current_age(None, 0, 0, 10, 5)

    def test_negative_timestamps_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(None, -1, 0, 0, 0)

    def test_non_int_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            current_age(None, 1.5, 0, 0, 0)  # type: ignore[arg-type]


class TestDecide(unittest.TestCase):
    NONE = CacheControl()

    def test_actions_constant(self) -> None:
        self.assertEqual(ACTIONS, ("bypass", "store_fresh", "revalidate", "serve_stale"))

    def test_fresh_within_lifetime(self) -> None:
        d = decide(self.NONE, parse_cache_control("max-age=60"), shared=True, age=10)
        self.assertEqual((d.action, d.freshness_lifetime, d.current_age, d.reason), ("store_fresh", 60, 10, "fresh"))

    def test_stale_at_lifetime_boundary_revalidates(self) -> None:
        d = decide(self.NONE, parse_cache_control("max-age=60"), shared=True, age=60)
        self.assertEqual((d.action, d.reason), ("revalidate", "stale"))

    def test_s_maxage_override_shared_vs_private(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(decide(self.NONE, response, shared=True, age=50).action, "store_fresh")
        self.assertEqual(decide(self.NONE, response, shared=False, age=50).action, "revalidate")

    def test_no_store_precedence_over_fresh(self) -> None:
        d = decide(self.NONE, parse_cache_control("max-age=60, no-store"), shared=True, age=0)
        self.assertEqual((d.action, d.reason), ("bypass", "no-store"))

    def test_request_no_store_wins(self) -> None:
        request = parse_cache_control("No-Store")
        d = decide(request, parse_cache_control("max-age=60, public"), shared=False, age=1)
        self.assertEqual(d.action, "bypass")

    def test_private_bypassed_only_in_shared_cache(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(self.NONE, response, shared=True, age=1).action, "bypass")
        self.assertEqual(decide(self.NONE, response, shared=False, age=1).action, "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        d = decide(parse_cache_control("no-cache"), parse_cache_control("max-age=60"), shared=True, age=1)
        self.assertEqual((d.action, d.reason), ("revalidate", "no-cache"))

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(self.NONE, response, shared=True, age=70).action, "serve_stale")
        self.assertEqual(decide(self.NONE, response, shared=True, age=90).action, "serve_stale")

    def test_stale_while_revalidate_window_expires(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        d = decide(self.NONE, response, shared=True, age=91)
        self.assertEqual((d.action, d.reason), ("revalidate", "stale"))

    def test_must_revalidate_disables_stale_while_revalidate(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(self.NONE, response, shared=True, age=70).action, "revalidate")

    def test_request_max_age_limits_freshness(self) -> None:
        d = decide(parse_cache_control("max-age=5"), parse_cache_control("max-age=60"), shared=True, age=10)
        self.assertEqual((d.action, d.reason), ("revalidate", "request-max-age"))

    def test_malformed_response_age_is_not_fresh(self) -> None:
        d = decide(self.NONE, parse_cache_control("max-age=-1"), shared=True, age=0)
        self.assertEqual((d.action, d.freshness_lifetime), ("revalidate", 0))

    def test_negative_age_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide(self.NONE, self.NONE, shared=True, age=-1)

    def test_wrong_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            decide({}, self.NONE, shared=True, age=0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
