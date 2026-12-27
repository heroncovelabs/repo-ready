import unittest

from repo_ready.http_cache_validator_d27o10c_236 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, PRIVATE, Public"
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

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, ())

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("foo=bar, max-age=5, , must-understand")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_malformed_age_directives_are_recorded(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "max-age=+3",
            "max-age=١٢",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))
                self.assertTrue(cc.has_invalid_freshness)

    def test_malformed_swr_is_not_freshness(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=-5")
        self.assertEqual(cc.invalid, ("stale-while-revalidate",))
        self.assertFalse(cc.has_invalid_freshness)


class TestDeltaSeconds(unittest.TestCase):
    def test_valid_and_capped(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds("9" * 30), MAX_DELTA_SECONDS)

    def test_invalid(self) -> None:
        for value in (None, "", "-1", "1e3", "0x10", '"'):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_only_is_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_no_explicit_freshness(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_invalid_freshness_is_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        age = current_age(
            now=1100.0,
            request_time=998.0,
            response_time=1000.0,
            date_value=990.0,
            age_header="5",
        )
        # apparent 10, corrected age value 5 + 2 = 7, resident 100.
        self.assertEqual(age, 110.0)

    def test_age_header_dominates(self) -> None:
        age = current_age(now=1000.0, request_time=1000.0, response_time=1000.0, age_header="30")
        self.assertEqual(age, 30.0)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for header in ("-5", "abc", "1.5", None):
            with self.subTest(header=header):
                age = current_age(
                    now=1010.0, request_time=1000.0, response_time=1000.0, age_header=header
                )
                self.assertEqual(age, 10.0)

    def test_future_date_does_not_go_negative(self) -> None:
        age = current_age(now=1000.0, request_time=1000.0, response_time=1000.0, date_value=2000.0)
        self.assertEqual(age, 0.0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_reused(self) -> None:
        decision = decide(None, "max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide(None, "max-age=60", age=60, shared=False).action, CacheAction.REVALIDATE)

    def test_s_maxage_override_changes_action(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(None, header, age=50, shared=True).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(None, header, age=50, shared=False).action, CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for request, response in (
            (None, "no-store, max-age=600, immutable, public"),
            ("no-store", "max-age=600, immutable"),
            (None, "No-Store, no-cache, stale-while-revalidate=60"),
        ):
            with self.subTest(request=request, response=response):
                for shared in (True, False):
                    decision = decide(request, response, age=0, shared=shared)
                    self.assertEqual(decision.action, CacheAction.BYPASS)
                    self.assertEqual(decision.reason, "no-store")

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide(None, header, age=0, shared=True).action, CacheAction.BYPASS)
        self.assertEqual(decide(None, header, age=0, shared=False).action, CacheAction.STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        decision = decide(None, "no-cache, max-age=600", age=0, shared=False)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_request_no_cache_revalidates_unless_immutable(self) -> None:
        self.assertEqual(decide("no-cache", "max-age=600", age=0, shared=False).action, CacheAction.REVALIDATE)
        self.assertEqual(
            decide("no-cache", "max-age=600, immutable", age=0, shared=False).action,
            CacheAction.STORE_FRESH,
        )

    def test_stale_immutable_revalidates(self) -> None:
        self.assertEqual(decide(None, "max-age=60, immutable", age=61, shared=False).action, CacheAction.REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=5", "max-age=600", age=10, shared=False).action, CacheAction.REVALIDATE)
        self.assertEqual(decide("max-age=50", "max-age=600", age=10, shared=False).action, CacheAction.STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, age=59, shared=False).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(None, header, age=60, shared=False).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(None, header, age=89, shared=False).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(None, header, age=90, shared=False).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_respects_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(None, header, age=110, shared=True).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(None, header, age=110, shared=False).action, CacheAction.REVALIDATE)

    def test_malformed_headers_never_crash(self) -> None:
        for request, response in (
            ("max-age=-1", "max-age=600"),
            ("max-age=abc", "max-age=600"),
            (None, "max-age=1.5, stale-while-revalidate=600"),
            (None, "s-maxage=-10"),
            (None, '=, ,,"unterminated, max-age=x'),
        ):
            with self.subTest(request=request, response=response):
                for shared in (True, False):
                    decision = decide(request, response, age=0, shared=shared)
                    self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_malformed_swr_falls_back_to_revalidate(self) -> None:
        decision = decide(None, "max-age=60, stale-while-revalidate=-1", age=70, shared=False)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_negative_age_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide(None, "max-age=60", age=-1, shared=False)

    def test_action_values(self) -> None:
        self.assertEqual(
            [action.value for action in CacheAction],
            ["store_fresh", "revalidate", "serve_stale", "bypass"],
        )


if __name__ == "__main__":
    unittest.main()
