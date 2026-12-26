import unittest

from repo_ready.http_cache_validator_d26o8b_099 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.errors, ())

    def test_absent_header_has_no_directives(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_multiple_field_lines_and_quoted_commas(self) -> None:
        cc = parse_cache_control(['private="Set-Cookie, X-Id"', "max-age=10"])
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_duplicate_wins_and_quoted_delta_is_accepted(self) -> None:
        cc = parse_cache_control('max-age="5", max-age=99')
        self.assertEqual(cc.max_age, 5)

    def test_request_directives(self) -> None:
        cc = parse_cache_control("max-stale, min-fresh=20")
        self.assertTrue(cc.max_stale_any)
        self.assertIsNone(cc.max_stale)
        self.assertEqual(cc.min_fresh, 20)
        self.assertEqual(parse_cache_control("max-stale=40").max_stale, 40)

    def test_huge_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "max-age=10 junk",
            "max-age=١٢",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(len(cc.errors), 1)

    def test_garbage_does_not_crash(self) -> None:
        for header in (',,, =, "unterminated', "=5", "s-maxage=-0x10, \x00"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsInstance(cc, CacheControl)

    def test_malformed_response_age_is_treated_as_stale(self) -> None:
        decision = decide_cache_action(None, "max-age=-5", shared=False)
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_invalidates_otherwise_valid_max_age(self) -> None:
        decision = decide_cache_action(None, "max-age=600, s-maxage=1.5", shared=True)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_request_directive_is_ignored(self) -> None:
        decision = decide_cache_action("max-age=oops", "max-age=60", shared=False, age=30)
        self.assertEqual(decision.action, "store_fresh")

    def test_malformed_age_header_is_ignored(self) -> None:
        self.assertEqual(current_age(age="-3"), 0)
        self.assertEqual(current_age(age="ten"), 0)
        self.assertEqual(current_age(age="7, 9"), 7)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=5000, date=1000), 60)

    def test_expires_minus_date(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1600, date=1000), 600)
        lifetime = freshness_lifetime(
            cc,
            shared=False,
            expires="Sun, 06 Nov 1994 08:49:37 GMT",
            date="Sun, 06 Nov 1994 08:39:37 GMT",
        )
        self.assertEqual(lifetime, 600)

    def test_invalid_expires_means_expired(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires="0", date=0), 0)

    def test_no_explicit_freshness(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(age="10", date=995, request_time=998, response_time=1000, now=1100)
        # corrected_initial_age = max(5, 10 + 2) = 12; resident_time = 100
        self.assertEqual(age, 112)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(date=900, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 100)


def action(request: str | None, response: str, *, shared: bool, age: int = 0) -> str:
    """Return just the action chosen for a stored response of the given age."""
    return decide_cache_action(request, response, shared=shared, age=age).action


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action(None, "max-age=60", shared=False, age=30)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)
        self.assertTrue(decision.is_fresh)

    def test_stale_response_revalidates(self) -> None:
        decision = decide_cache_action(None, "max-age=60", shared=False, age=60)
        self.assertEqual(decision.action, "revalidate")
        self.assertFalse(decision.is_fresh)

    def test_s_maxage_override_in_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(action(None, header, shared=True, age=120), "store_fresh")
        self.assertEqual(action(None, header, shared=False, age=120), "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        for request, response in (
            (None, "no-store, max-age=600, immutable, public"),
            (None, "No-Store, no-cache, stale-while-revalidate=60"),
            ("no-store", "max-age=600"),
            ("max-stale", "NO-STORE, max-age=0"),
        ):
            for shared in (True, False):
                with self.subTest(request=request, response=response, shared=shared):
                    decision = decide_cache_action(request, response, shared=shared, age=1)
                    self.assertEqual(decision.action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(action(None, "private, max-age=60", shared=True), "bypass")
        self.assertEqual(action(None, "private, max-age=60", shared=False), "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(action(None, "no-cache, max-age=600", shared=False), "revalidate")
        self.assertEqual(action("No-Cache", "max-age=600", shared=True), "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(None, header, shared=False, age=50), "store_fresh")
        self.assertEqual(action(None, header, shared=False, age=75), "serve_stale")
        self.assertEqual(action(None, header, shared=False, age=90), "serve_stale")
        self.assertEqual(action(None, header, shared=False, age=91), "revalidate")

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(action(None, header, shared=True, age=110), "serve_stale")
        self.assertEqual(action(None, header, shared=False, age=110), "revalidate")

    def test_must_revalidate_blocks_serving_stale(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(action(None, header, shared=False, age=70), "revalidate")

    def test_proxy_revalidate_applies_to_shared_caches(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(action(None, header, shared=True, age=70), "revalidate")
        self.assertEqual(action(None, header, shared=False, age=70), "serve_stale")

    def test_request_max_age_min_fresh_and_max_stale(self) -> None:
        self.assertEqual(action("max-age=10", "max-age=600", shared=False, age=20), "revalidate")
        self.assertEqual(action("min-fresh=50", "max-age=60", shared=False, age=20), "revalidate")
        self.assertEqual(action("max-stale=30", "max-age=60", shared=False, age=80), "serve_stale")
        self.assertEqual(action("max-stale=10", "max-age=60", shared=False, age=80), "revalidate")
        self.assertEqual(action("max-stale", "max-age=60", shared=False, age=9999), "serve_stale")

    def test_immutable_fresh_response_is_served(self) -> None:
        header = "public, max-age=31536000, immutable"
        self.assertEqual(action(None, header, shared=True, age=86400), "store_fresh")

    def test_accepts_parsed_cache_control_and_timing(self) -> None:
        decision = decide_cache_action(
            CacheControl(),
            parse_cache_control("max-age=100"),
            shared=False,
            date=1000,
            request_time=1000,
            response_time=1000,
            now=1050,
        )
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.current_age, 50)

    def test_decisions_are_deterministic(self) -> None:
        results = {decide_cache_action(None, "max-age=60", shared=True, age=61) for _ in range(5)}
        self.assertEqual(len(results), 1)


if __name__ == "__main__":
    unittest.main()
