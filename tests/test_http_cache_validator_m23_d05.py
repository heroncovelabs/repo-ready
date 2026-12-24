import unittest

from repo_ready.http_cache_validator_m23_d05 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestParse(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
        parsed = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
        )
        self.assertEqual(
            parsed,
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

    def test_empty_and_multiple_lines(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())
        self.assertEqual(
            parse_cache_control(["max-age=5", "no-store"]),
            CacheControl(max_age=5, no_store=True),
        )

    def test_quoted_values(self) -> None:
        parsed = parse_cache_control('no-cache="Set-Cookie, no-store", max-age="7"')
        self.assertEqual(parsed, CacheControl(max_age=7, no_cache=True))

    def test_unmatched_quote_does_not_hide_directives(self) -> None:
        self.assertTrue(parse_cache_control('x="abc, no-store').no_store)

    def test_malformed_seconds_are_rejected(self) -> None:
        for bad in ("-1", "1.5", "abc", "", "+5", '"', "\u0665"):
            for name in ("max-age", "s-maxage", "stale-while-revalidate"):
                with self.subTest(name=name, bad=bad):
                    member = f"{name}={bad}"
                    parsed = parse_cache_control(member)
                    self.assertEqual(parsed, CacheControl(invalid=(member,)))
        self.assertEqual(
            parse_cache_control("max-age").invalid, ("max-age",)
        )

    def test_first_valid_value_wins(self) -> None:
        parsed = parse_cache_control("max-age=x, max-age=10, max-age=20")
        self.assertEqual(parsed.max_age, 10)
        self.assertEqual(parsed.invalid, ("max-age=x",))

    def test_huge_values_are_capped(self) -> None:
        parsed = parse_cache_control("max-age=" + "9" * 5000)
        self.assertEqual(parsed.max_age, MAX_DELTA_SECONDS)

    def test_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_cache_control([b"no-store"])  # type: ignore[list-item]


class TestAgeAndLifetime(unittest.TestCase):
    def test_parse_age(self) -> None:
        self.assertEqual(parse_age("10, 20"), 10)
        self.assertEqual(parse_age(3), 3)
        for bad in (None, "-1", "1.5", "x", -1, 1.5, True):
            with self.subTest(bad=bad):
                self.assertIsNone(parse_age(bad))
        with self.assertRaises(TypeError):
            parse_age([1])  # type: ignore[arg-type]

    def test_current_age(self) -> None:
        # max(apparent 5, 10 + delay 2) + resident 20
        self.assertEqual(
            current_age(125, 105, request_time=103, date_value=100, age="10"),
            32,
        )
        # apparent age dominates: max(50, 0) + 1
        self.assertEqual(current_age(101, 100, date_value=50), 51)
        self.assertEqual(current_age(110, 100, age="-5"), 10)
        self.assertEqual(current_age(90, 100, date_value=200), 0)

    def test_current_age_invalid_times(self) -> None:
        with self.assertRaises(TypeError):
            current_age("1", 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            current_age(float("nan"), 0)

    def test_s_maxage_override(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(freshness_lifetime(header, shared=True), 100)
        self.assertEqual(freshness_lifetime(header), 10)
        shared = evaluate_cache(header, current_age=50, shared=True)
        private = evaluate_cache(header, current_age=50)
        self.assertEqual(shared.action, "store_fresh")
        self.assertEqual(private.action, "revalidate")

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime(None, expires=160, date_value=100), 60)
        self.assertEqual(freshness_lifetime(None, expires=90, date_value=100), 0)
        self.assertEqual(freshness_lifetime("max-age=5", expires=160), 5)
        self.assertEqual(freshness_lifetime(None), 0)
        with self.assertRaises(ValueError):
            freshness_lifetime(None, expires=160)


class TestDecision(unittest.TestCase):
    def action(self, response, request=None, age=0, shared=False) -> str:
        return evaluate_cache(
            response, request, current_age=age, shared=shared
        ).action

    def test_fresh_boundary(self) -> None:
        self.assertEqual(self.action("max-age=60", age=59), "store_fresh")
        self.assertEqual(self.action("max-age=60", age=60), "revalidate")

    def test_no_store_precedence(self) -> None:
        header = "no-store, no-cache, max-age=60, stale-while-revalidate=60"
        for shared in (False, True):
            self.assertEqual(self.action(header, shared=shared), "bypass")
        self.assertEqual(self.action("max-age=60", "no-store"), "bypass")
        self.assertEqual(self.action("no-cache", "no-store"), "bypass")

    def test_private_and_public(self) -> None:
        self.assertEqual(self.action("private, max-age=60", shared=True), "bypass")
        self.assertEqual(self.action("private, max-age=60"), "store_fresh")
        self.assertEqual(
            self.action("public, max-age=60", shared=True), "store_fresh"
        )

    def test_no_cache(self) -> None:
        self.assertEqual(self.action("no-cache, max-age=60"), "revalidate")
        self.assertEqual(self.action("max-age=60", "No-Cache"), "revalidate")

    def test_request_max_age(self) -> None:
        self.assertEqual(
            self.action("max-age=60", "max-age=10", age=10), "store_fresh"
        )
        self.assertEqual(
            self.action("max-age=60", "max-age=10", age=11), "revalidate"
        )

    def test_immutable_reload(self) -> None:
        header = "max-age=60, immutable"
        self.assertEqual(self.action(header, "max-age=0", age=5), "store_fresh")
        self.assertEqual(
            self.action(header, "max-age=0", age=5, shared=True), "revalidate"
        )
        self.assertEqual(self.action(header, "no-cache", age=5), "revalidate")
        self.assertEqual(self.action(header, "max-age=0", age=70), "revalidate")

    def test_stale_while_revalidate(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        for age, expected in (
            (59, "store_fresh"),
            (60, "serve_stale"),
            (89, "serve_stale"),
            (90, "revalidate"),
        ):
            with self.subTest(age=age):
                self.assertEqual(self.action(header, age=age), expected)
                self.assertEqual(
                    self.action(header, age=age, shared=True), expected
                )
        self.assertEqual(
            self.action(header, "max-age=100", age=70), "revalidate"
        )

    def test_stale_forbidden(self) -> None:
        base = "max-age=0, stale-while-revalidate=30"
        self.assertEqual(self.action(base + ", must-revalidate"), "revalidate")
        for extra in (", proxy-revalidate", ", s-maxage=0"):
            with self.subTest(extra=extra):
                self.assertEqual(
                    self.action(base + extra, shared=True), "revalidate"
                )
                self.assertEqual(self.action(base + extra), "serve_stale")

    def test_malformed_headers_do_not_crash(self) -> None:
        decision = evaluate_cache("max-age=-5, s-maxage=1.5, ,=,;", shared=True)
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_deterministic_decision_fields(self) -> None:
        first = evaluate_cache("max-age=60", current_age=1)
        self.assertEqual(first, evaluate_cache("max-age=60", current_age=1))
        self.assertEqual(first.current_age, 1)
        self.assertEqual(first.reason, "fresh")

    def test_invalid_current_age(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_cache("max-age=1", current_age=-1)
        with self.assertRaises(TypeError):
            evaluate_cache("max-age=1", current_age="1")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
