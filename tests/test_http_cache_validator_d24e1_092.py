import unittest

from repo_ready.http_cache_validator_d24e1_092 import (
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


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private"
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
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('max-age="10", private="Set-Cookie, X-A", Public')
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_huge_delta_seconds_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, 2**31)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-understand, foo=bar, max-age=1")
        self.assertEqual(cc, CacheControl(max_age=1))


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", '"-3"', "١٢"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_missing_argument_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=x")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_forces_revalidation(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=-5", shared=False), 0)
        decision = decide("max-age=abc", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.reason, "malformed response age directive")

    def test_malformed_s_maxage_only_matters_for_shared_caches(self) -> None:
        cc = "max-age=60, s-maxage=1.5"
        self.assertEqual(decide(cc, age=0, shared=True).action, REVALIDATE)
        self.assertEqual(decide(cc, age=0, shared=False).action, STORE_FRESH)

    def test_malformed_request_max_age_ignored(self) -> None:
        decision = decide("max-age=60", "max-age=-1", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_negative_ages_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", age=-1, shared=False)
        with self.assertRaises(ValueError):
            current_age(
                date_value=0, request_time=0, response_time=0, now=0, age_value=-1
            )


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = "max-age=60, s-maxage=300"
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        cc = "max-age=60, s-maxage=300"
        self.assertEqual(decide(cc, age=100, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=100, shared=False).action, REVALIDATE)

    def test_no_lifetime_directive(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_9111_age_calculation(self) -> None:
        age = current_age(
            date_value=1000,
            request_time=1002,
            response_time=1005,
            now=1100,
            age_value=10,
        )
        # corrected_initial_age = max(5, 10 + 3) = 13; resident_time = 95.
        self.assertEqual(age, 108)

    def test_apparent_age_never_negative(self) -> None:
        age = current_age(
            date_value=2000, request_time=1000, response_time=1000, now=1000
        )
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("no-store, max-age=600, immutable, no-cache", None),
            ("max-age=600, stale-while-revalidate=60", "no-store"),
        ):
            with self.subTest(response=response, request=request):
                decision = decide(response, request, age=0, shared=False)
                self.assertEqual(decision.action, BYPASS)
                self.assertEqual(decision.reason, "no-store")

    def test_private_bypasses_shared_cache_only(self) -> None:
        cc = "private, max-age=60"
        self.assertEqual(decide(cc, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(cc, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        decision = decide("no-cache, max-age=60", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_directives_force_revalidation(self) -> None:
        cases = (("No-Cache", 0, REVALIDATE), ("max-age=5", 10, REVALIDATE))
        cases += (("max-age=10", 10, STORE_FRESH),)
        for request, age, expected in cases:
            with self.subTest(request=request, age=age):
                decision = decide("max-age=60", request, age=age, shared=False)
                self.assertEqual(decision.action, expected)

    def test_fresh_immutable_ignores_request_revalidation(self) -> None:
        decision = decide("max-age=60, immutable", "no-cache", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        stale = decide("max-age=60, immutable", "no-cache", age=60, shared=False)
        self.assertEqual(stale.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(cc, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        cc = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(cc, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=110, shared=False).action, REVALIDATE)

    def test_decision_reports_figures(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=12, shared=True)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 12)
        self.assertEqual(decision.reason, "fresh")

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30", "max-age=100")
        first = decide(*args, age=70, shared=True)
        self.assertEqual(first, decide(*args, age=70, shared=True))
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
