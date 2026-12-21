import hashlib
import unittest

from repo_ready.swarm_utils_card_dedup_fingerprinter import (
    MAX_DEPTH,
    CardFingerprintError,
    canonical_card_json,
    find_duplicate_cards,
    fingerprint_card,
)


def card(**overrides):
    fields = {
        "title": "Add a license file",
        "visibility": "public repo",
        "tier": "Graded",
        "paths": ["LICENSE", "README.md"],
    }
    fields.update(overrides)
    return fields


def nested(levels):
    value = "leaf"
    for _ in range(levels):
        value = [value]
    return value


class TestCanonicalCardJson(unittest.TestCase):
    def test_sorted_compact_unescaped_output(self) -> None:
        text = canonical_card_json({"b": ("é", None), "a": {"d": True, "c": 1.5}})
        self.assertEqual(text, '{"a":{"c":1.5,"d":true},"b":["é",null]}')

    def test_excludes_only_top_level_fields(self) -> None:
        text = canonical_card_json({"id": 7, "meta": {"id": 8}}, exclude=["id"])
        self.assertEqual(text, '{"meta":{"id":8}}')

    def test_does_not_modify_the_input(self) -> None:
        source = card(title="  padded  ", id="one")
        canonical_card_json(source, exclude=["id"])
        self.assertEqual(source, card(title="  padded  ", id="one"))


class TestFingerprintCard(unittest.TestCase):
    def test_matches_versioned_sha256_of_canonical_form(self) -> None:
        expected = hashlib.sha256(b'card-dedup:v1\n{"tier":"Graded"}').hexdigest()
        self.assertEqual(fingerprint_card({"tier": "Graded"}), expected)

    def test_ignores_incidental_differences(self) -> None:
        pairs = {
            "key order": ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
            "outer whitespace": ({" a ": " x\t"}, {"a": "x"}),
            "line endings": ({"a": "x\r\ny\rz"}, {"a": "x\ny\nz"}),
            "unicode form": ({"caf\u00e9": "\u00e9"}, {"cafe\u0301": "e\u0301"}),
            "integral float": ({"a": 2.0, "b": -0.0}, {"a": 2, "b": 0}),
            "tuple and list": ({"a": (1, 2)}, {"a": [1, 2]}),
        }
        for name, (left, right) in pairs.items():
            with self.subTest(name):
                self.assertEqual(fingerprint_card(left), fingerprint_card(right))

    def test_keeps_meaningful_differences(self) -> None:
        changes = {
            "visibility": {"visibility": "private repo"},
            "case": {"tier": "graded"},
            "inner whitespace": {"title": "Add a  license file"},
            "list order": {"paths": ["README.md", "LICENSE"]},
            "extra null": {"note": None},
            "extra empty": {"note": []},
        }
        for name, change in changes.items():
            with self.subTest(name):
                self.assertNotEqual(fingerprint_card(card()), fingerprint_card(card(**change)))

    def test_types_stay_distinct(self) -> None:
        values = [True, 1, "1", 1.5, None, "", [], {}]
        self.assertEqual(len({fingerprint_card({"a": v}) for v in values}), len(values))

    def test_excluded_fields_do_not_affect_result(self) -> None:
        self.assertEqual(
            fingerprint_card(card(id="one"), exclude=(name for name in [" id "])),
            fingerprint_card(card()),
        )

    def test_nesting_limit(self) -> None:
        fingerprint_card({"a": nested(MAX_DEPTH - 1)})
        with self.assertRaisesRegex(CardFingerprintError, "nests deeper"):
            fingerprint_card({"a": nested(MAX_DEPTH)})

    def test_rejects_self_reference(self) -> None:
        loop: list = []
        loop.extend([loop, loop])
        with self.assertRaisesRegex(CardFingerprintError, "nests deeper"):
            fingerprint_card({"a": loop})

    def test_rejects_invalid_cards(self) -> None:
        invalid = {
            "not a mapping": ["title"],
            "none": None,
            "empty": {},
            "non-string key": {1: "x"},
            "blank key": {"  ": "x"},
            "colliding keys": {"a": 1, " a": 2},
            "nested colliding keys": {"m": {"a": 1, "a ": 2}},
            "nan": {"a": float("nan")},
            "infinity": {"a": [float("-inf")]},
            "set": {"a": {"x"}},
            "bytes": {"a": b"x"},
            "object": {"a": object()},
            "lone surrogate": {"a": "\ud800"},
            "huge integer": {"a": 10**5000},
        }
        for name, value in invalid.items():
            with self.subTest(name), self.assertRaises(CardFingerprintError):
                fingerprint_card(value)

    def test_error_names_the_offending_field(self) -> None:
        with self.assertRaisesRegex(CardFingerprintError, r"card\.a\.b\[1\]"):
            fingerprint_card({"a": {"b": [0, b"x"]}})

    def test_rejects_card_with_every_field_excluded(self) -> None:
        with self.assertRaisesRegex(CardFingerprintError, "no fields"):
            fingerprint_card({"id": 1}, exclude=["id"])

    def test_rejects_invalid_exclude(self) -> None:
        for exclude in ("id", b"id", None, 3, [1]):
            with self.subTest(exclude=exclude), self.assertRaises(CardFingerprintError):
                fingerprint_card(card(), exclude=exclude)


class TestFindDuplicateCards(unittest.TestCase):
    def test_groups_positions_by_first_occurrence(self) -> None:
        private = card(visibility="private repo")
        cards = [private, card(), card(title="Other"), card(), dict(private)]
        result = find_duplicate_cards(iter(cards))
        self.assertEqual(
            list(result.items()),
            [
                (fingerprint_card(private), (0, 4)),
                (fingerprint_card(card()), (1, 3)),
            ],
        )

    def test_applies_exclude_to_every_card(self) -> None:
        cards = [card(id=1), card(id=2)]
        self.assertEqual(find_duplicate_cards(cards), {})
        result = find_duplicate_cards(cards, exclude=iter(["id"]))
        self.assertEqual(list(result.values()), [(0, 1)])

    def test_no_cards(self) -> None:
        self.assertEqual(find_duplicate_cards([]), {})

    def test_rejects_non_iterable_input(self) -> None:
        for cards in (card(), "cards", None):
            with self.subTest(cards=cards), self.assertRaises(CardFingerprintError):
                find_duplicate_cards(cards)

    def test_error_reports_card_position(self) -> None:
        with self.assertRaisesRegex(CardFingerprintError, "card 1: "):
            find_duplicate_cards([card(), {}])


if __name__ == "__main__":
    unittest.main()
