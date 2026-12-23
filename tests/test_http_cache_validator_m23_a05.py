import unittest

from repo_ready.http_cache_validator_m23_a05 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
            "Immutable, PRIVATE, Public"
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

    def test_multiple_field_lines_and_quoted_arguments(self) -> None:
        cc = parse_cache_control(['private="Set-Cookie, Vary"', 'max-age="300"'])
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 300)
        self.assertEqual(cc.invalid, ())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, must-understand"), CacheControl())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=20").max_age, 10)

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_and_empty_arguments_are_rejected(self) -> None:
        cc = parse_cache_control('max-age, s-maxage="", stale-while-revalidate=')
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('max-age="10', "=,=,==", '"', "max-age=1e3", "max-age=١٢"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsInstance(cc, CacheControl)
                self.assertIsNone(cc.max_age)

    def test_invalid_max_age_makes_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=-1", shared=False, expires=200, date=100), 0)
        decision = decide("max-age=abc", shared=False, current_age=0)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_invalid_s_maxage_makes_shared_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=-1, max-age=60", shared=True), 0)
        self.assertEqual(freshness_lifetime("s-maxage=-1, max-age=60", shared=False), 60)

    def test_invalid_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=-5", shared=False, current_age=12)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_malformed_age_header(self) -> None:
        for value in ("-3", "1.5", "abc", "", -3, None, True):
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertEqual(current_age(now=100, request_time=100, response_time=100, age="-7"), 0)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=True), 600)
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, shared=True, current_age=300).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(header, shared=False, current_age=300).action, CacheAction.REVALIDATE)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True, expires=1300, date=1000), 300)
        self.assertEqual(freshness_lifetime(None, shared=True, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime("max-age=5", shared=True, expires=1300, date=1000), 5)

    def test_no_explicit_freshness(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_9111_age_calculation(self) -> None:
        # apparent_age = 10, corrected_age_value = 5 + 2, resident_time = 30
        age = current_age(now=1040, request_time=1008, response_time=1010, date=1000, age="5")
        self.assertEqual(age, 40)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(now=1010, request_time=1000, response_time=1000, date=1000, age=100)
        self.assertEqual(age, 110)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        self.assertEqual(current_age(now=900, request_time=1000, response_time=1000, date=2000), 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide("max-age=60", shared=True, current_age=10)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(decide("max-age=60", shared=True, current_age=60).action, CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("no-store, max-age=600, immutable, stale-while-revalidate=60", None),
            ("no-cache, no-store", None),
            ("max-age=600, public", "No-Store"),
        ):
            with self.subTest(response=response, request=request):
                decision = decide(response, request=request, shared=False, current_age=0)
                self.assertEqual(decision.action, CacheAction.BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True, current_age=0).action, CacheAction.BYPASS)
        self.assertEqual(
            decide("private, max-age=60", shared=False, current_age=0).action, CacheAction.STORE_FRESH
        )

    def test_response_no_cache_requires_revalidation(self) -> None:
        decision = decide("no-cache, max-age=600, immutable", shared=False, current_age=0)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, shared=False, current_age=59).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(header, shared=False, current_age=60).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(header, shared=False, current_age=89).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(header, shared=False, current_age=90).action, CacheAction.REVALIDATE)

    def test_request_directives_force_revalidation(self) -> None:
        header = "max-age=600, stale-while-revalidate=60"
        self.assertEqual(
            decide(header, request="no-cache", shared=False, current_age=0).action, CacheAction.REVALIDATE
        )
        self.assertEqual(
            decide(header, request="max-age=10", shared=False, current_age=20).action, CacheAction.REVALIDATE
        )
        self.assertEqual(
            decide(header, request="max-age=10", shared=False, current_age=5).action, CacheAction.STORE_FRESH
        )

    def test_immutable_fresh_response_ignores_request_revalidation(self) -> None:
        header = "max-age=600, immutable"
        decision = decide(header, request="no-cache, max-age=0", shared=False, current_age=100)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        stale = decide(header, request="no-cache", shared=False, current_age=600)
        self.assertEqual(stale.action, CacheAction.REVALIDATE)

    def test_accepts_parsed_cache_control(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, shared=False, current_age=0), decide("max-age=60", shared=False, current_age=0))

    def test_actions_are_plain_strings(self) -> None:
        self.assertEqual(
            [action.value for action in CacheAction],
            ["store_fresh", "revalidate", "serve_stale", "bypass"],
        )
        self.assertEqual(CacheAction.SERVE_STALE, "serve_stale")


if __name__ == "__main__":
    unittest.main()
