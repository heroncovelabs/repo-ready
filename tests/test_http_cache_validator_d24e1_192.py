import unittest

from repo_ready.http_cache_validator_d24e1_192 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


def _decide(response: str, request: str | None = None, *, shared: bool, age: int):
    return decide(
        parse_cache_control(response),
        parse_cache_control(request),
        shared=shared,
        age=age,
    )


class ParseTests(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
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
        self.assertEqual(parse_cache_control(" , ,, "), CacheControl())

    def test_quoted_values_and_field_name_arguments(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id", public')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=20").max_age, 10)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)


class MalformedHeaderTests(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", " ", "1e3", "+5", "١٢"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, s-maxage={value}")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_missing_argument_is_rejected(self) -> None:
        cc = parse_cache_control("max-age, stale-while-revalidate")
        self.assertEqual(cc.invalid, ("max-age", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"unterminated, max-age=5', "=,=,=", "max-age==5", ";;;"):
            with self.subTest(header=header):
                parse_cache_control(header)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        cc = parse_cache_control("max-age=-5")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(_decide("max-age=-5", shared=False, age=0).action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_only_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=abc")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_stale_while_revalidate_gives_no_window(self) -> None:
        decision = _decide("max-age=10, stale-while-revalidate=1.5", shared=False, age=11)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        decision = _decide("max-age=60", "max-age=x", shared=False, age=1)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        for age in ("-3", "abc", "2.5", -3):
            with self.subTest(age=age):
                self.assertEqual(
                    current_age(request_time=100, response_time=100, now=110, age=age),
                    10,
                )


class FreshnessTests(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(_decide("max-age=60, s-maxage=600", shared=True, age=300).action, STORE_FRESH)
        self.assertEqual(_decide("max-age=60, s-maxage=600", shared=False, age=300).action, REVALIDATE)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=1100, date=1000), 100)
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_current_age(self) -> None:
        # apparent age 5, corrected age value 20 + 2 delay, resident 30.
        self.assertEqual(
            current_age(request_time=98, response_time=100, now=130, date=95, age="20"),
            52,
        )
        # Date in the future of the response time does not make age negative.
        self.assertEqual(current_age(request_time=100, response_time=100, now=100, date=200), 0)


class DecisionTests(unittest.TestCase):
    def test_fresh_response_is_reused(self) -> None:
        decision = _decide("max-age=60", shared=False, age=59)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 59))

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(_decide("max-age=60", shared=False, age=60).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("no-store, max-age=600, stale-while-revalidate=60, immutable, public", None),
            ("No-Cache, NO-STORE", None),
            ("max-age=600", "no-store"),
        ):
            for shared in (True, False):
                with self.subTest(response=response, request=request, shared=shared):
                    decision = _decide(response, request, shared=shared, age=0)
                    self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(_decide("private, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(_decide("private, max-age=60", shared=False, age=0).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(_decide("no-cache, max-age=60", shared=False, age=0).action, REVALIDATE)
        self.assertEqual(_decide("max-age=60", "no-cache", shared=False, age=0).action, REVALIDATE)

    def test_immutable_ignores_request_no_cache_while_fresh(self) -> None:
        self.assertEqual(_decide("max-age=60, immutable", "no-cache", shared=False, age=10).action, STORE_FRESH)
        self.assertEqual(_decide("max-age=60, immutable", "no-cache", shared=False, age=61).action, REVALIDATE)

    def test_request_max_age_limits_reuse(self) -> None:
        self.assertEqual(_decide("max-age=600", "max-age=10", shared=False, age=11).action, REVALIDATE)
        self.assertEqual(_decide("max-age=600", "max-age=10", shared=False, age=10).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(_decide(header, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(_decide(header, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(_decide(header, shared=False, age=90).action, SERVE_STALE)
        self.assertEqual(_decide(header, shared=False, age=91).action, REVALIDATE)

    def test_stale_while_revalidate_uses_s_maxage_in_shared_caches(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(_decide(header, shared=True, age=110).action, SERVE_STALE)
        self.assertEqual(_decide(header, shared=False, age=110).action, REVALIDATE)

    def test_must_revalidate_forbids_serving_stale(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(_decide(header + ", must-revalidate", shared=False, age=70).action, REVALIDATE)
        self.assertEqual(_decide(header + ", proxy-revalidate", shared=True, age=70).action, REVALIDATE)
        self.assertEqual(_decide(header + ", proxy-revalidate", shared=False, age=70).action, SERVE_STALE)

    def test_decisions_are_deterministic(self) -> None:
        header = "s-maxage=5, max-age=1, stale-while-revalidate=10"
        results = {_decide(header, shared=True, age=age) for age in (7,) * 5}
        self.assertEqual(len(results), 1)


if __name__ == "__main__":
    unittest.main()
