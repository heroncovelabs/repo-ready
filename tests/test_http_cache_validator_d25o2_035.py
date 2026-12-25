import unittest

from repo_ready.http_cache_validator_d25o2_035 import (
    MAX_DELTA_SECONDS,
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
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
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

    def test_multiple_header_lines_are_combined(self) -> None:
        cc = parse_cache_control(["max-age=10", "public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Id", max-age="45"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 45)
        self.assertEqual(cc.invalid, ())

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-understand, foo=bar, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_fractional_and_non_numeric_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "+5", "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, s-maxage={value}")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("max-age, stale-while-revalidate")
        self.assertEqual(cc.invalid, ("max-age", "stale-while-revalidate"))

    def test_conflicting_duplicates_are_rejected(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=6").invalid, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=5, max-age=5").max_age, 5)

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"unterminated, max-age=', "=,=,=", "max-age==5", "\x00;;"):
            with self.subTest(header=header):
                parse_cache_control(header)
                decide(header, age=0, shared=True)

    def test_malformed_freshness_is_treated_as_stale(self) -> None:
        decision = decide("max-age=-60", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_when_shared(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=x", shared=True), 0)
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=x", shared=False), 60)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(' "7" '), 7)
        self.assertIsNone(parse_delta_seconds("-7"))
        self.assertIsNone(parse_delta_seconds(None))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(freshness_lifetime(header, shared=True), 300)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(decide(header, age=120, shared=True).action, "store_fresh")
        self.assertEqual(decide(header, age=120, shared=False).action, "revalidate")

    def test_no_directives_means_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_9111_age_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, date_value=995, age_value="10", now=1100
        )
        # corrected_initial_age = max(1002 - 995, 10 + 2) = 12; resident = 98.
        self.assertEqual(age, 110)

    def test_defaults_measure_resident_time_only(self) -> None:
        self.assertEqual(current_age(response_time=50, now=80), 30)

    def test_malformed_age_header_is_ignored(self) -> None:
        for value in ("-5", "abc", "1.5", -5, None):
            with self.subTest(value=value):
                self.assertEqual(current_age(response_time=0, now=10, age_value=value), 10)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=100", age=10, shared=False)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 100)
        self.assertEqual(decision.current_age, 10)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, no-cache, max-age=600, stale-while-revalidate=60, immutable"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(header, age=0, shared=shared).action, "bypass")
        self.assertEqual(
            decide("max-age=600", age=0, shared=False, request="no-store, no-cache").action,
            "bypass",
        )

    def test_private_bypasses_only_shared_caches(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, "bypass")
        self.assertEqual(decide("private, max-age=60", age=0, shared=False).action, "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", age=0, shared=False).action, "revalidate")
        self.assertEqual(
            decide("max-age=60, immutable", age=0, shared=False, request="no-cache").action,
            "revalidate",
        )

    def test_request_max_age(self) -> None:
        self.assertEqual(
            decide("max-age=600", age=30, shared=False, request="max-age=10").action, "revalidate"
        )
        self.assertEqual(
            decide("max-age=600", age=5, shared=False, request="max-age=10").action, "store_fresh"
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59, shared=False).action, "store_fresh")
        self.assertEqual(decide(header, age=60, shared=False).action, "serve_stale")
        self.assertEqual(decide(header, age=89, shared=False).action, "serve_stale")
        self.assertEqual(decide(header, age=90, shared=False).action, "revalidate")

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        header = "no-cache, max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=70, shared=False).action, "revalidate")

    def test_accepts_parsed_cache_control(self) -> None:
        cc = parse_cache_control("max-age=5")
        self.assertEqual(decide(cc, age=1, shared=True).action, "store_fresh")


if __name__ == "__main__":
    unittest.main()
