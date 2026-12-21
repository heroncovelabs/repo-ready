import json
import unittest

from repo_ready.bt_subnet_uid_slot_consolidator import (
    SIGNATURE,
    ConsolidationPlan,
    RosterError,
    WorkerSlot,
    consolidate,
    parse_roster,
)


def _record(worker_id: str, netuid: int, uid: int, hotkey: str) -> dict[str, object]:
    return {"worker_id": worker_id, "netuid": netuid, "uid": uid, "hotkey": hotkey}


CONSOLIDATED_ROSTER = [
    _record("public-repo-worker-b", 7, 12, "hk-alpha"),
    _record("public-repo-worker-a", 7, 12, "hk-alpha"),
    _record("private-repo-worker-a", 7, 12, "hk-alpha"),
]

REDUNDANT_ROSTER = [
    _record("graded-worker-1", 7, 40, "hk-beta"),
    _record("graded-worker-2", 7, 12, "hk-alpha"),
    _record("graded-worker-3", 7, 12, "hk-alpha"),
    _record("graded-worker-4", 7, 3, "hk-gamma"),
    _record("graded-worker-5", 2, 9, "hk-alpha"),
]


class ParseRosterTests(unittest.TestCase):
    def test_returns_sorted_normalized_slots(self) -> None:
        slots = parse_roster([_record("  w2 ", 1, 5, " hk "), _record("w1", 1, 5, "hk")])
        self.assertEqual(
            slots,
            (WorkerSlot(1, 5, "w1", "hk"), WorkerSlot(1, 5, "w2", "hk")),
        )

    def test_accepts_generator_and_empty_roster(self) -> None:
        self.assertEqual(parse_roster(r for r in []), ())
        self.assertEqual(len(parse_roster(iter(CONSOLIDATED_ROSTER))), 3)

    def test_rejects_non_sequence_roster(self) -> None:
        for bad in ("roster", b"roster", {"worker_id": "w"}, 42):
            with self.subTest(bad=bad), self.assertRaises(RosterError):
                parse_roster(bad)  # type: ignore[arg-type]

    def test_rejects_non_mapping_record(self) -> None:
        with self.assertRaisesRegex(RosterError, "record 0: expected a mapping"):
            parse_roster([["w1", 1, 2, "hk"]])  # type: ignore[list-item]

    def test_rejects_missing_and_unknown_fields(self) -> None:
        with self.assertRaisesRegex(RosterError, "missing field\\(s\\) hotkey, uid"):
            parse_roster([{"worker_id": "w1", "netuid": 1}])
        record = _record("w1", 1, 2, "hk")
        record["region"] = "public repo"
        with self.assertRaisesRegex(RosterError, "unknown field\\(s\\) region"):
            parse_roster([record])

    def test_rejects_bad_field_types_and_values(self) -> None:
        cases = {
            "blank worker": _record("  ", 1, 2, "hk"),
            "non-string worker": _record(5, 1, 2, "hk"),  # type: ignore[arg-type]
            "blank hotkey": _record("w1", 1, 2, ""),
            "bool uid": _record("w1", 1, True, "hk"),
            "float netuid": _record("w1", 1.0, 2, "hk"),  # type: ignore[arg-type]
            "string uid": _record("w1", 1, "2", "hk"),  # type: ignore[arg-type]
            "negative uid": _record("w1", 1, -1, "hk"),
            "negative netuid": _record("w1", -3, 2, "hk"),
        }
        for label, record in cases.items():
            with self.subTest(label), self.assertRaises(RosterError):
                parse_roster([record])

    def test_enforces_max_uids(self) -> None:
        self.assertEqual(len(parse_roster([_record("w1", 1, 255, "hk")])), 1)
        with self.assertRaisesRegex(RosterError, "uid 256 must be below 256"):
            parse_roster([_record("w1", 1, 256, "hk")])
        with self.assertRaisesRegex(RosterError, "uid 4 must be below 4"):
            parse_roster([_record("w1", 1, 4, "hk")], max_uids=4)
        for bad in (0, -1, True, 2.5):
            with self.subTest(max_uids=bad), self.assertRaises(RosterError):
                parse_roster([], max_uids=bad)  # type: ignore[arg-type]

    def test_rejects_duplicate_worker_ids(self) -> None:
        with self.assertRaisesRegex(RosterError, "duplicate worker_id 'w1'"):
            parse_roster([_record("w1", 1, 2, "hk"), _record(" w1", 3, 4, "hk2")])

    def test_rejects_slot_claimed_by_two_hotkeys(self) -> None:
        with self.assertRaisesRegex(RosterError, "netuid 1 uid 2 is claimed by two hotkeys"):
            parse_roster([_record("w1", 1, 2, "hk-a"), _record("w2", 1, 2, "hk-b")])

    def test_rejects_hotkey_on_two_uids_of_one_subnet(self) -> None:
        with self.assertRaisesRegex(RosterError, "registered on uids 2 and 9"):
            parse_roster([_record("w1", 1, 9, "hk"), _record("w2", 1, 2, "hk")])

    def test_same_hotkey_may_serve_different_subnets(self) -> None:
        slots = parse_roster([_record("w1", 1, 2, "hk"), _record("w2", 3, 2, "hk")])
        self.assertEqual(len(slots), 2)


class ConsolidateTests(unittest.TestCase):
    def test_single_uid_fleet_is_consolidated(self) -> None:
        plan = consolidate(parse_roster(CONSOLIDATED_ROSTER))
        self.assertTrue(plan.is_consolidated)
        self.assertEqual(plan.redundant_slot_count, 0)
        (subnet,) = plan.subnets
        self.assertEqual(subnet.keep_uid, 12)
        self.assertEqual(subnet.keep_hotkey, "hk-alpha")
        self.assertEqual(
            subnet.workers,
            ("private-repo-worker-a", "public-repo-worker-a", "public-repo-worker-b"),
        )
        self.assertEqual(subnet.redundant_uids, ())
        self.assertEqual(subnet.workers_to_move, ())

    def test_flags_redundant_uids_and_keeps_busiest_slot(self) -> None:
        plan = consolidate(parse_roster(REDUNDANT_ROSTER))
        self.assertFalse(plan.is_consolidated)
        self.assertEqual(plan.redundant_slot_count, 2)
        self.assertEqual([s.netuid for s in plan.subnets], [2, 7])
        subnet_two, subnet_seven = plan.subnets
        self.assertTrue(subnet_two.is_consolidated)
        self.assertEqual(subnet_seven.keep_uid, 12)
        self.assertEqual(subnet_seven.workers, ("graded-worker-2", "graded-worker-3"))
        self.assertEqual(subnet_seven.redundant_uids, (3, 40))
        self.assertEqual(subnet_seven.workers_to_move, ("graded-worker-1", "graded-worker-4"))

    def test_ties_keep_lowest_uid(self) -> None:
        plan = consolidate(
            parse_roster([_record("w1", 1, 30, "hk-a"), _record("w2", 1, 8, "hk-b")])
        )
        (subnet,) = plan.subnets
        self.assertEqual(subnet.keep_uid, 8)
        self.assertEqual(subnet.keep_hotkey, "hk-b")
        self.assertEqual(subnet.redundant_uids, (30,))
        self.assertEqual(subnet.workers_to_move, ("w1",))

    def test_is_deterministic_regardless_of_input_order(self) -> None:
        forward = consolidate(parse_roster(REDUNDANT_ROSTER))
        backward = consolidate(parse_roster(list(reversed(REDUNDANT_ROSTER))))
        self.assertEqual(forward, backward)
        unsorted = consolidate(
            [WorkerSlot(7, 40, "graded-worker-1", "hk-beta")]
            + list(parse_roster(REDUNDANT_ROSTER[1:]))
        )
        self.assertEqual(unsorted, forward)

    def test_empty_roster(self) -> None:
        plan = consolidate([])
        self.assertEqual(plan, ConsolidationPlan(subnets=()))
        self.assertTrue(plan.is_consolidated)
        self.assertIn("Roster is empty", plan.render_markdown())

    def test_rejects_non_slot_entries(self) -> None:
        with self.assertRaisesRegex(RosterError, "expects WorkerSlot entries"):
            consolidate([_record("w1", 1, 2, "hk")])  # type: ignore[list-item]

    def test_rejects_inconsistent_slots_built_directly(self) -> None:
        with self.assertRaises(RosterError):
            consolidate([WorkerSlot(1, 2, "w1", "hk"), WorkerSlot(1, 3, "w1", "hk2")])
        with self.assertRaises(RosterError):
            consolidate([WorkerSlot(1, 2, "w1", "hk-a"), WorkerSlot(1, 2, "w2", "hk-b")])

    def test_worker_slot_validates_on_construction(self) -> None:
        with self.assertRaises(RosterError):
            WorkerSlot(1, -2, "w1", "hk")
        with self.assertRaises(RosterError):
            WorkerSlot(1, 2, "", "hk")


class OutputTests(unittest.TestCase):
    def test_to_dict_is_json_serializable(self) -> None:
        data = consolidate(parse_roster(REDUNDANT_ROSTER)).to_dict()
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertEqual(data["redundant_slot_count"], 2)
        self.assertEqual(
            data["subnets"][1],  # type: ignore[index]
            {
                "netuid": 7,
                "keep_uid": 12,
                "keep_hotkey": "hk-alpha",
                "workers": ["graded-worker-2", "graded-worker-3"],
                "redundant_uids": [3, 40],
                "workers_to_move": ["graded-worker-1", "graded-worker-4"],
            },
        )

    def test_render_markdown(self) -> None:
        text = consolidate(parse_roster(REDUNDANT_ROSTER)).render_markdown()
        self.assertEqual(
            text,
            "# Subnet UID slot consolidation\n"
            "\n"
            "- netuid 2: OK, uid 9 serves 1 worker(s)\n"
            "- netuid 7: keep uid 12; redundant uid(s) 3, 40; "
            "move graded-worker-1, graded-worker-4\n"
            "\n"
            f"Signed, {SIGNATURE}\n",
        )
        self.assertEqual(SIGNATURE, "The Ormas team")


if __name__ == "__main__":
    unittest.main()
