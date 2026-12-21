import math

import pytest

from repo_ready.offload_proposal_markdown_builder import (
    SIGNATURE,
    OffloadTask,
    build_offload_proposal,
    parse_tasks,
    rank_tasks,
)


def task(**overrides):
    base = {
        "id": "T-1",
        "title": "Pin CI actions",
        "score": 90,
        "estimated_hours": 2.5,
        "verification": ["pytest -q"],
        "graded": True,
    }
    base.update(overrides)
    return base


def sample_tasks():
    return [
        task(id="T-3", title="Add lockfile", score=70, estimated_hours=1, graded=False,
             verification=["pip check"]),
        task(id="T-1", title="Pin CI actions", score=90, estimated_hours=2.5),
        task(id="T-2", title="Fix flaky test", score=90, estimated_hours=1.5,
             verification=["pytest -q", "ruff check ."]),
        task(id="T-4", title="Rewrite core", score=20, estimated_hours=40),
    ]


EXPECTED_SAMPLE = """\
# Offload proposal: acme/api

Repository: acme/api (public repo)

Tasks reviewed: 4. Offloadable (score 50 or higher): 3. Listed: 3.

## Top offloadable tasks

| Rank | Task | Title | Score | Est. hours | Graded |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | T-2 | Fix flaky test | 90 | 1.5 | yes |
| 2 | T-1 | Pin CI actions | 90 | 2.5 | yes |
| 3 | T-3 | Add lockfile | 70 | 1.0 | no |

## Verification commands

```sh
pytest -q
ruff check .
pip check
```

## Recommended Gamma pilot scope

- T-2: Fix flaky test (1.5 h)
- T-1: Pin CI actions (2.5 h)

Total estimated effort: 4.0 h across 2 Graded tasks.

Each pilot task is accepted only when all of its verification commands pass.

---

The Ormas team
"""


def test_full_document_matches_golden_output():
    assert build_offload_proposal("acme/api", "public", sample_tasks()) == EXPECTED_SAMPLE


def test_output_is_deterministic_regardless_of_input_order():
    tasks = sample_tasks()
    first = build_offload_proposal("acme/api", "public", tasks)
    second = build_offload_proposal("acme/api", "public", list(reversed(tasks)))
    assert first == second


def test_private_repo_label_and_case_insensitive_visibility():
    out = build_offload_proposal("acme/core", "  PRIVATE ", [task()])
    assert "Repository: acme/core (private repo)" in out
    assert "public repo" not in out


def test_signed_by_team_and_ends_with_newline():
    out = build_offload_proposal("acme/api", "public", [task()])
    assert SIGNATURE == "The Ormas team"
    assert out.endswith("\n\nThe Ormas team\n")


def test_top_n_limits_listed_tasks_and_commands():
    out = build_offload_proposal("acme/api", "public", sample_tasks(), top_n=1)
    assert "| 1 | T-2 |" in out
    assert "T-1" not in out
    assert "pip check" not in out
    assert "Listed: 1." in out


def test_pilot_size_limits_pilot_scope():
    out = build_offload_proposal("acme/api", "public", sample_tasks(), pilot_size=1)
    assert "- T-2: Fix flaky test (1.5 h)" in out
    assert "- T-1:" not in out
    assert "across 1 Graded task." in out


def test_min_score_threshold_is_inclusive():
    out = build_offload_proposal("acme/api", "public", sample_tasks(), min_score=70)
    assert "| 3 | T-3 |" in out
    out = build_offload_proposal("acme/api", "public", sample_tasks(), min_score=71)
    assert "T-3" not in out
    assert "Offloadable (score 71 or higher): 2." in out


def test_no_offloadable_tasks():
    out = build_offload_proposal("acme/api", "public", [task(score=10)])
    assert "No tasks met the offload threshold." in out
    assert "No verification commands to run." in out
    assert "No Graded tasks are in scope yet." in out
    assert out.endswith(SIGNATURE + "\n")


def test_empty_task_list_is_allowed():
    out = build_offload_proposal("acme/api", "public", [])
    assert "Tasks reviewed: 0." in out
    assert "No tasks met the offload threshold." in out


def test_ungraded_only_tasks_have_no_pilot():
    out = build_offload_proposal("acme/api", "public", [task(graded=False)])
    assert "| 1 | T-1 | Pin CI actions | 90 | 2.5 | no |" in out
    assert "No Graded tasks are in scope yet." in out


def test_defaults_for_optional_fields():
    minimal = {"id": "T-9", "title": "Tidy docs", "score": 60, "verification": ["make docs"]}
    (parsed,) = parse_tasks([minimal])
    assert parsed == OffloadTask("T-9", "Tidy docs", 60, 0.0, ("make docs",), False)


def test_pipes_are_escaped_in_table_cells():
    out = build_offload_proposal("acme/api", "public", [task(title="a | b")])
    assert "| a \\| b |" in out


def test_values_are_stripped():
    out = build_offload_proposal(" acme/api ", "public", [task(id=" T-1 ", title=" X ")])
    assert "# Offload proposal: acme/api\n" in out
    assert "| 1 | T-1 | X |" in out


def test_rank_tasks_tie_breaks_on_hours_then_id():
    tasks = parse_tasks([
        task(id="B", score=80, estimated_hours=1),
        task(id="A", score=80, estimated_hours=1),
        task(id="C", score=80, estimated_hours=0.5),
        task(id="D", score=95, estimated_hours=9),
    ])
    assert [t.task_id for t in rank_tasks(tasks)] == ["D", "C", "A", "B"]


def test_no_internal_or_vendor_terms_in_output():
    out = build_offload_proposal("acme/api", "private", sample_tasks()).lower()
    for term in ("reserve", "margin", "price", "cost", "model", "provider"):
        assert term not in out


@pytest.mark.parametrize(
    ("repo", "visibility", "tasks", "error"),
    [
        (None, "public", [], TypeError),
        ("", "public", [], ValueError),
        ("a\nb", "public", [], ValueError),
        ("acme/api", 1, [], TypeError),
        ("acme/api", "internal", [], ValueError),
        ("acme/api", "public", "tasks", TypeError),
        ("acme/api", "public", None, TypeError),
        ("acme/api", "public", ["not a mapping"], TypeError),
    ],
)
def test_invalid_arguments(repo, visibility, tasks, error):
    with pytest.raises(error):
        build_offload_proposal(repo, visibility, tasks)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"id": None}, TypeError),
        ({"id": "  "}, ValueError),
        ({"title": 5}, TypeError),
        ({"title": "two\nlines"}, ValueError),
        ({"score": "90"}, TypeError),
        ({"score": True}, TypeError),
        ({"score": 90.0}, TypeError),
        ({"score": -1}, ValueError),
        ({"score": 101}, ValueError),
        ({"estimated_hours": "2"}, TypeError),
        ({"estimated_hours": False}, TypeError),
        ({"estimated_hours": -0.5}, ValueError),
        ({"estimated_hours": math.nan}, ValueError),
        ({"estimated_hours": math.inf}, ValueError),
        ({"verification": "pytest -q"}, TypeError),
        ({"verification": None}, TypeError),
        ({"verification": []}, ValueError),
        ({"verification": [""]}, ValueError),
        ({"verification": ["pytest\nrm -rf /"]}, ValueError),
        ({"verification": [3]}, TypeError),
        ({"graded": "yes"}, TypeError),
    ],
)
def test_invalid_task_fields(overrides, error):
    with pytest.raises(error):
        build_offload_proposal("acme/api", "public", [task(**overrides)])


def test_missing_required_field_raises():
    broken = task()
    del broken["score"]
    with pytest.raises(TypeError):
        build_offload_proposal("acme/api", "public", [broken])


def test_duplicate_task_ids_rejected():
    with pytest.raises(ValueError, match="duplicate task id"):
        build_offload_proposal("acme/api", "public", [task(), task(title="Other")])


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"top_n": 0}, ValueError),
        ({"top_n": "3"}, TypeError),
        ({"top_n": True}, TypeError),
        ({"pilot_size": 0}, ValueError),
        ({"pilot_size": 1.5}, TypeError),
        ({"min_score": -1}, ValueError),
        ({"min_score": 101}, ValueError),
        ({"min_score": None}, TypeError),
    ],
)
def test_invalid_options(kwargs, error):
    with pytest.raises(error):
        build_offload_proposal("acme/api", "public", [task()], **kwargs)
