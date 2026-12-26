import unittest

from repo_ready.http_cache_validator_d25o6b_035 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    StoredResponse,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


def _stored(cache_control: str | None, **kwargs: object) -> StoredResponse:
    fields: dict = {"request_time": 1000, "response_time": 1000, "date": 1000}
    fields.update(kwargs)
    return StoredResponse(cache_control, **fields)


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

    def test_empty_or_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_commas_do_not_split_directives(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age=5')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 5)

    def test_quoted_delta_seconds_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="10"').max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_malformed_age_directives_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", " ", "1e3", "+5", "５"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-3")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control(None)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=100, expires=400), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=400, expires=100), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_freshness_is_stale(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=500), 0)
        cc = parse_cache_control("s-maxage=-1, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        response = _stored(None, request_time=998, response_time=1000, date=990, age="5")
        # apparent 10, corrected age 5 + 2 = 7 -> initial 10, plus 20 resident.
        self.assertEqual(current_age(response, now=1020), 30)

    def test_age_header_dominates_when_larger(self) -> None:
        response = _stored(None, request_time=998, age="100")
        self.assertEqual(current_age(response, now=1000), 102)

    def test_missing_date_uses_response_time(self) -> None:
        response = _stored(None, date=None)
        self.assertEqual(current_age(response, now=1010), 10)

    def test_malformed_age_header_is_ignored(self) -> None:
        for age in ("-5", "abc", "1.5"):
            with self.subTest(age=age):
                self.assertEqual(current_age(_stored(None, age=age), now=1010), 10)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide(_stored("max-age=60"), now=1030)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide(_stored("max-age=60"), now=1060).action, REVALIDATE)

    def test_s_maxage_override(self) -> None:
        response = _stored("max-age=10, s-maxage=100")
        self.assertEqual(decide(response, now=1050, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(response, now=1050, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = _stored(
            "max-age=600, immutable, stale-while-revalidate=60, public, no-store"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(response, now=1001, shared=shared).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide(_stored("max-age=600"), now=1001, request_cache_control="no-store")
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = _stored("private, max-age=60")
        self.assertEqual(decide(response, now=1001, shared=True).action, BYPASS)
        self.assertEqual(decide(response, now=1001, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        self.assertEqual(decide(_stored("no-cache, max-age=60"), now=1001).action, REVALIDATE)

    def test_request_directives_force_revalidation(self) -> None:
        response = _stored("max-age=60")
        self.assertEqual(
            decide(response, now=1030, request_cache_control="No-Cache").action, REVALIDATE
        )
        self.assertEqual(
            decide(response, now=1030, request_cache_control="max-age=10").action, REVALIDATE
        )
        self.assertEqual(
            decide(response, now=1030, request_cache_control="max-age=40").action, STORE_FRESH
        )

    def test_immutable_fresh_response_ignores_request_revalidation(self) -> None:
        response = _stored("max-age=60, immutable")
        decision = decide(response, now=1030, request_cache_control="no-cache, max-age=0")
        self.assertEqual(decision.action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        response = _stored("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, now=1059).action, STORE_FRESH)
        self.assertEqual(decide(response, now=1060).action, SERVE_STALE)
        self.assertEqual(decide(response, now=1089).action, SERVE_STALE)
        self.assertEqual(decide(response, now=1090).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        response = _stored("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, now=1070).action, REVALIDATE)
        response = _stored("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(response, now=1070, shared=True).action, REVALIDATE)
        self.assertEqual(decide(response, now=1070, shared=False).action, SERVE_STALE)

    def test_malformed_headers_never_crash_and_revalidate(self) -> None:
        for header in (
            "max-age=-60",
            "max-age=sixty",
            "max-age=1.5, stale-while-revalidate=x",
            'max-age="',
            "=, ;;, max-age==5",
        ):
            with self.subTest(header=header):
                decision = decide(_stored(header, age="bogus"), now=1001)
                self.assertEqual(decision.action, REVALIDATE)
                self.assertEqual(decision.freshness_lifetime, 0)

    def test_decisions_are_deterministic(self) -> None:
        response = _stored("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, now=1070), decide(response, now=1070))


if __name__ == "__main__":
    unittest.main()
