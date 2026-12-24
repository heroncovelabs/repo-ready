import unittest

from repo_ready.http_cache_validator_d24a6_280 import (
    ACTIONS,
    DELTA_SECONDS_MAX,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_are_combined(self) -> None:
        cc = parse_cache_control(["public", "max-age=10"])
        self.assertTrue(cc.public)
        self.assertEqual(cc.max_age, 10)

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age="15"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 15)
        self.assertEqual(cc.invalid, frozenset())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, max-age=3"), CacheControl(max_age=3))

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, DELTA_SECONDS_MAX)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ["-1", "1.5", "abc", "", "+5", " ", "1e3", "٣"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertIsNone(parse_delta_seconds(None))
        self.assertEqual(parse_delta_seconds(" 42 "), 42)

    def test_malformed_directives_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=2.5, stale-while-revalidate")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid, frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
        )

    def test_malformed_first_occurrence_is_not_replaced(self) -> None:
        cc = parse_cache_control("max-age=oops, max-age=60")
        self.assertIsNone(cc.max_age)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_invalid_max_age_makes_response_stale(self) -> None:
        decision = decide("max-age=-30", current_age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, "revalidate")

    def test_invalid_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=x", current_age=12, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=100", "max-age=-5", current_age=50, shared=False)
        self.assertEqual(decision.action, "store_fresh")

    def test_garbage_header_does_not_crash(self) -> None:
        decision = decide('max-age="=,,=", ===, "unterminated', current_age=0, shared=True)
        self.assertIn(decision.action, ACTIONS)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_invalid_s_maxage_makes_shared_cache_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_freshness_information(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            date=1000, request_time=1001, response_time=1003, now=1013, age_header="5"
        )
        # corrected_age_value = 5 + 2 = 7 beats apparent_age = 3; resident 10.
        self.assertEqual(age, 17)

    def test_apparent_age_used_when_larger(self) -> None:
        age = current_age(date=900, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 100)

    def test_clock_skew_and_malformed_age_header(self) -> None:
        age = current_age(
            date=2000, request_time=1000, response_time=1000, now=1004, age_header="-9"
        )
        self.assertEqual(age, 4)

    def test_response_before_request_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date=0, request_time=10, response_time=5, now=20)


class TestDecide(unittest.TestCase):
    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=300"
        shared = decide(header, current_age=120, shared=True)
        private = decide(header, current_age=120, shared=False)
        self.assertEqual((shared.action, shared.freshness_lifetime), ("store_fresh", 300))
        self.assertEqual((private.action, private.freshness_lifetime), ("revalidate", 60))

    def test_no_store_takes_precedence(self) -> None:
        for response, request in [
            ("no-store, max-age=600, immutable, public, stale-while-revalidate=60", None),
            ("max-age=600, immutable", "no-store"),
            ("NO-STORE, no-cache", "no-cache"),
        ]:
            with self.subTest(response=response, request=request):
                for shared in (True, False):
                    decision = decide(response, request, current_age=0, shared=shared)
                    self.assertEqual(decision.action, "bypass")

    def test_private_bypasses_only_shared_cache(self) -> None:
        self.assertEqual(decide("private, max-age=60", current_age=0, shared=True).action, "bypass")
        self.assertEqual(
            decide("private, max-age=60", current_age=0, shared=False).action, "store_fresh"
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, current_age=59, shared=False).action, "store_fresh")
        self.assertEqual(decide(header, current_age=60, shared=False).action, "serve_stale")
        self.assertEqual(decide(header, current_age=90, shared=False).action, "serve_stale")
        self.assertEqual(decide(header, current_age=91, shared=False).action, "revalidate")

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        swr = "max-age=60, stale-while-revalidate=30"
        cases = [
            (f"{swr}, must-revalidate", False),
            (f"{swr}, proxy-revalidate", True),
            (f"{swr}, s-maxage=60", True),
            (f"{swr}, no-cache", False),
        ]
        for header, shared in cases:
            with self.subTest(header=header, shared=shared):
                self.assertEqual(decide(header, current_age=70, shared=shared).action, "revalidate")
        self.assertEqual(
            decide(f"{swr}, proxy-revalidate", current_age=70, shared=False).action, "serve_stale"
        )

    def test_request_no_cache_forces_revalidation(self) -> None:
        decision = decide("max-age=600", "No-Cache", current_age=1, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(decide("max-age=600", "max-age=30", current_age=31, shared=True).action, "revalidate")
        self.assertEqual(decide("max-age=600", "max-age=30", current_age=30, shared=True).action, "store_fresh")

    def test_immutable_ignores_request_no_cache_while_fresh(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide(header, "no-cache", current_age=10, shared=True).action, "store_fresh")
        self.assertEqual(decide(header, "no-cache", current_age=600, shared=True).action, "revalidate")

    def test_decision_reports_inputs(self) -> None:
        decision = decide(parse_cache_control("max-age=10"), current_age=4, shared=False)
        self.assertEqual(decision.freshness_lifetime, 10)
        self.assertEqual(decision.current_age, 4)
        self.assertTrue(decision.reason)

    def test_negative_current_age_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=10", current_age=-1, shared=False)


if __name__ == "__main__":
    unittest.main()
