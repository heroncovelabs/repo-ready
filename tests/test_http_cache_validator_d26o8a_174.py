import unittest

from repo_ready.http_cache_validator_d26o8a_174 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

NO_DIRECTIVES = CacheControl()


def action(response: str, *, age: int, shared: bool = False, request: str = "") -> str:
    return decide(
        parse_cache_control(request),
        parse_cache_control(response),
        age=age,
        shared=shared,
    ).action


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_recognised_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, public"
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

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=10, S-MAXAGE=20, No-Store, PUBLIC")
        self.assertEqual((cc.max_age, cc.s_maxage), (10, 20))
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), NO_DIRECTIVES)
        self.assertEqual(parse_cache_control(""), NO_DIRECTIVES)
        self.assertEqual(parse_cache_control(" , ,"), NO_DIRECTIVES)

    def test_quoted_values_and_field_name_arguments(self) -> None:
        cc = parse_cache_control('max-age="60", no-cache="Set-Cookie, X-Id", private="X"')
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-understand, foo=bar, max-age=1")
        self.assertEqual(cc, CacheControl(max_age=1))

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "soon", "", "1e3", "+5", '"-2"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, public")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))
                self.assertTrue(cc.public)

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=abc")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_raise(self) -> None:
        for header in ('max-age="5, public', "=,=,", '"""', "max-age==3", "\x00;;"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        response = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(response, shared=False, date=0, expires=600), 0)
        self.assertEqual(action("max-age=-10", age=0), REVALIDATE)

    def test_malformed_s_maxage_only_matters_to_shared_caches(self) -> None:
        self.assertEqual(action("s-maxage=1.5, max-age=60", age=10, shared=True), REVALIDATE)
        self.assertEqual(action("s-maxage=1.5, max-age=60", age=10), STORE_FRESH)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-42"))

    def test_malformed_age_header_counts_as_zero(self) -> None:
        age = current_age(request_time=100, response_time=100, now=130, age_header="-5")
        self.assertEqual(age, 30)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        response = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(response, shared=False, date=0, expires=600), 60)

    def test_expires_minus_date(self) -> None:
        self.assertEqual(freshness_lifetime(NO_DIRECTIVES, shared=True, date=100, expires=400), 300)
        self.assertEqual(freshness_lifetime(NO_DIRECTIVES, shared=True, date=400, expires=100), 0)

    def test_no_freshness_information(self) -> None:
        self.assertEqual(freshness_lifetime(NO_DIRECTIVES, shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=160), 60)

    def test_age_header_and_response_delay(self) -> None:
        age = current_age(request_time=100, response_time=102, now=110, date=102, age_header="30")
        self.assertEqual(age, 30 + 2 + 8)

    def test_apparent_age_from_date(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=50, age_header="10")
        self.assertEqual(age, 50)

    def test_clock_skew_never_gives_negative_age(self) -> None:
        age = current_age(request_time=100, response_time=100, now=90, date=200)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide(NO_DIRECTIVES, parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(action("max-age=60", age=60), REVALIDATE)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        self.assertEqual(action("max-age=10, s-maxage=100", age=50, shared=True), STORE_FRESH)
        self.assertEqual(action("max-age=10, s-maxage=100", age=50, shared=False), REVALIDATE)
        self.assertEqual(action("max-age=100, s-maxage=10", age=50, shared=True), REVALIDATE)

    def test_response_no_store_takes_precedence(self) -> None:
        for response in (
            "no-store, max-age=600",
            "no-store, no-cache",
            "max-age=600, immutable, NO-STORE",
            "no-store, stale-while-revalidate=600",
        ):
            with self.subTest(response=response):
                self.assertEqual(action(response, age=0), BYPASS)
                self.assertEqual(action(response, age=0, shared=True), BYPASS)

    def test_request_no_store_takes_precedence(self) -> None:
        self.assertEqual(action("max-age=600, immutable", age=0, request="no-store"), BYPASS)

    def test_private_response(self) -> None:
        self.assertEqual(action("private, max-age=60", age=0, shared=True), BYPASS)
        self.assertEqual(action("private, max-age=60", age=0, shared=False), STORE_FRESH)
        self.assertEqual(action("public, private, max-age=60", age=0, shared=True), BYPASS)

    def test_public_response_in_shared_cache(self) -> None:
        self.assertEqual(action("public, max-age=60", age=0, shared=True), STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        self.assertEqual(action("no-cache, max-age=600", age=0), REVALIDATE)

    def test_request_no_cache_and_max_age_revalidate(self) -> None:
        self.assertEqual(action("max-age=600", age=0, request="no-cache"), REVALIDATE)
        self.assertEqual(action("max-age=600", age=30, request="max-age=10"), REVALIDATE)
        self.assertEqual(action("max-age=600", age=5, request="max-age=10"), STORE_FRESH)

    def test_fresh_immutable_ignores_request_revalidation(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(action(response, age=30, request="no-cache"), STORE_FRESH)
        self.assertEqual(action(response, age=30, request="max-age=0"), STORE_FRESH)
        self.assertEqual(action(response, age=600, request="no-cache"), REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(response, age=59), STORE_FRESH)
        self.assertEqual(action(response, age=60), SERVE_STALE)
        self.assertEqual(action(response, age=90), SERVE_STALE)
        self.assertEqual(action(response, age=91), REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        self.assertEqual(action("max-age=0, no-cache, stale-while-revalidate=60", age=10), REVALIDATE)
        self.assertEqual(
            action("max-age=0, stale-while-revalidate=60", age=10, request="no-cache"), REVALIDATE
        )

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        self.assertEqual(action("max-age=60, stale-while-revalidate=-30", age=70), REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        request = parse_cache_control("max-age=100")
        response = parse_cache_control("s-maxage=50, stale-while-revalidate=20")
        decisions = {decide(request, response, age=60, shared=True) for _ in range(5)}
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions.pop().action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
