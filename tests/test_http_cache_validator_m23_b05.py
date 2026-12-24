import unittest

from repo_ready.http_cache_validator_m23_b05 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
)

EMPTY = CacheControl()


class TestParse(unittest.TestCase):
    def test_none_and_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), EMPTY)
        self.assertEqual(parse_cache_control(""), EMPTY)
        self.assertEqual(parse_cache_control("   "), EMPTY)
        self.assertEqual(parse_cache_control(42), EMPTY)  # type: ignore[arg-type]

    def test_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, stale-while-revalidate=30, "
            "no-cache, no-store, immutable, private, public"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=5, No-Store, S-MaxAge=9, PRIVATE, Immutable")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 9)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.immutable)

    def test_whitespace_and_quoted_values(self) -> None:
        cc = parse_cache_control('  max-age = "30" ,, no-cache="Set-Cookie" ')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.invalid, ())

    def test_private_with_qualifier(self) -> None:
        self.assertTrue(parse_cache_control('private="Authorization"').private)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-revalidate, foo=bar, max-age=1")
        self.assertEqual(cc.max_age, 1)
        self.assertEqual(cc.invalid, ())

    def test_first_valid_value_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=1, max-age=9").max_age, 1)


class TestMalformed(unittest.TestCase):
    def test_negative_is_rejected(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=-5")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_non_integer_is_rejected(self) -> None:
        cc = parse_cache_control("max-age=abc, stale-while-revalidate=1.5")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "stale-while-revalidate"))

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("max-age, max-age=")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age", "max-age"))

    def test_plus_sign_and_empty_quotes_rejected(self) -> None:
        cc = parse_cache_control('max-age=+5, s-maxage=""')
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(len(cc.invalid), 2)

    def test_malformed_does_not_hide_valid_directives(self) -> None:
        cc = parse_cache_control("max-age=-1, no-store")
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_age_header_rejects_bad_values(self) -> None:
        self.assertIsNone(parse_age_header(None))
        self.assertIsNone(parse_age_header("-3"))
        self.assertIsNone(parse_age_header("soon"))
        self.assertIsNone(parse_age_header(5))  # type: ignore[arg-type]
        self.assertEqual(parse_age_header(" 7 "), 7)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        age = current_age(
            age_header="-10",
            date=1000.0,
            request_time=1000.0,
            response_time=1000.0,
            now=1005.0,
        )
        self.assertEqual(age, 5.0)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_zero_overrides_for_shared(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_no_directive_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime(EMPTY, shared=True), 0)
        self.assertEqual(freshness_lifetime(EMPTY, shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        age = current_age(
            age_header=None,
            date=100.0,
            request_time=100.0,
            response_time=100.0,
            now=130.0,
        )
        self.assertEqual(age, 30.0)

    def test_age_header_adds_to_age(self) -> None:
        age = current_age(
            age_header="20",
            date=100.0,
            request_time=100.0,
            response_time=100.0,
            now=110.0,
        )
        self.assertEqual(age, 30.0)

    def test_apparent_age_used_when_larger(self) -> None:
        # Date is 50s before response arrived: apparent age 50 beats Age 5.
        age = current_age(
            age_header="5",
            date=50.0,
            request_time=100.0,
            response_time=100.0,
            now=100.0,
        )
        self.assertEqual(age, 50.0)

    def test_never_negative(self) -> None:
        age = current_age(
            age_header=None,
            date=200.0,
            request_time=100.0,
            response_time=100.0,
            now=90.0,
        )
        self.assertEqual(age, 0.0)


class TestDecideAction(unittest.TestCase):
    def decide(self, req: str, resp: str, *, shared: bool = True, age: float = 0.0) -> str:
        return decide_action(
            parse_cache_control(req),
            parse_cache_control(resp),
            shared=shared,
            age=age,
        )

    def test_fresh_is_store_fresh(self) -> None:
        self.assertEqual(self.decide("", "max-age=60", age=10), STORE_FRESH)

    def test_stale_without_swr_revalidates(self) -> None:
        self.assertEqual(self.decide("", "max-age=60", age=60), REVALIDATE)

    def test_no_freshness_info_revalidates(self) -> None:
        self.assertEqual(self.decide("", "", age=0), REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        resp = "max-age=10, s-maxage=100"
        self.assertEqual(self.decide("", resp, shared=True, age=50), STORE_FRESH)
        self.assertEqual(self.decide("", resp, shared=False, age=50), REVALIDATE)

    def test_no_store_request_wins(self) -> None:
        self.assertEqual(self.decide("no-store", "max-age=60"), BYPASS)

    def test_no_store_response_wins_over_swr(self) -> None:
        resp = "max-age=10, stale-while-revalidate=100, no-store"
        self.assertEqual(self.decide("", resp, age=20), BYPASS)

    def test_no_store_wins_over_fresh(self) -> None:
        self.assertEqual(self.decide("", "max-age=60, no-store", age=1, shared=False), BYPASS)

    def test_private_response_bypasses_shared_cache(self) -> None:
        self.assertEqual(self.decide("", "max-age=60, private", age=1), BYPASS)

    def test_private_response_stored_by_private_cache(self) -> None:
        self.assertEqual(self.decide("", "max-age=60, private", shared=False, age=1), STORE_FRESH)

    def test_no_cache_forces_revalidate(self) -> None:
        self.assertEqual(self.decide("no-cache", "max-age=60", age=1), REVALIDATE)
        self.assertEqual(self.decide("", "max-age=60, no-cache", age=1), REVALIDATE)

    def test_stale_while_revalidate_serves_stale(self) -> None:
        resp = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(self.decide("", resp, age=10), SERVE_STALE)
        self.assertEqual(self.decide("", resp, age=39), SERVE_STALE)

    def test_stale_while_revalidate_window_expires(self) -> None:
        resp = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(self.decide("", resp, age=40), REVALIDATE)

    def test_stale_while_revalidate_zero_revalidates(self) -> None:
        self.assertEqual(self.decide("", "max-age=10, stale-while-revalidate=0", age=10), REVALIDATE)

    def test_no_cache_beats_swr(self) -> None:
        resp = "max-age=10, stale-while-revalidate=30, no-cache"
        self.assertEqual(self.decide("", resp, age=12), REVALIDATE)

    def test_request_max_age_lowers_lifetime(self) -> None:
        self.assertEqual(self.decide("max-age=5", "max-age=60", age=10), REVALIDATE)
        self.assertEqual(self.decide("max-age=20", "max-age=60", age=10), STORE_FRESH)

    def test_malformed_headers_do_not_crash_decision(self) -> None:
        self.assertEqual(self.decide("max-age=-1", "max-age=abc", age=0), REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        results = {self.decide("", "max-age=10, stale-while-revalidate=5", age=12) for _ in range(5)}
        self.assertEqual(results, {SERVE_STALE})


if __name__ == "__main__":
    unittest.main()
