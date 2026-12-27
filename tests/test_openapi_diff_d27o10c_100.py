import copy
import unittest

from repo_ready.openapi_diff_d27o10c_100 import compare_openapi


def _doc(paths: dict, components: dict | None = None) -> dict:
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        doc["components"] = components
    return doc


def _body_op(schema: dict, required: bool | None = None, status_schema: dict | None = None) -> dict:
    body: dict = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    op: dict = {
        "requestBody": body,
        "responses": {
            "200": {
                "description": "ok",
                "content": {"application/json": {"schema": status_schema or {"type": "object"}}},
            }
        },
    }
    return op


def _get_op(params: list | None = None, responses: dict | None = None) -> dict:
    op: dict = {"responses": responses or {"200": {"description": "ok"}}}
    if params is not None:
        op["parameters"] = params
    return op


def _kinds(report) -> list[str]:
    return [change.kind for change in report.changes]


def _find(report, kind: str):
    matches = [change for change in report.changes if change.kind == kind]
    if len(matches) != 1:
        raise AssertionError(f"expected one {kind!r} change, got {_kinds(report)}")
    return matches[0]


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op()}, "/b": {"get": _get_op()}})
        cand = _doc({"/a": {"get": _get_op()}})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        change = _find(report, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/b")

    def test_removed_method_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op(), "delete": _get_op()}})
        cand = _doc({"/a": {"get": _get_op()}})
        report = compare_openapi(base, cand)
        change = _find(report, "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/a", "delete"))

    def test_removed_status_code_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok"}, "404": {"description": "nf"}})}})
        cand = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok"}})}})
        report = compare_openapi(base, cand)
        change = _find(report, "status_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.status, "404")

    def test_removed_response_property_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object"}, status_schema={
            "type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}}
        )}})
        cand = _doc({"/a": {"post": _body_op({"type": "object"}, status_schema={
            "type": "object", "properties": {"id": {"type": "string"}}}
        )}})
        report = compare_openapi(base, cand)
        change = _find(report, "field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.field, change.media_type), ("name", "application/json"))
        self.assertEqual(change.status, "200")

    def test_removed_parameter_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op([{"name": "q", "in": "query", "schema": {"type": "string"}}])}})
        cand = _doc({"/a": {"get": _get_op([])}})
        change = _find(compare_openapi(base, cand), "parameter_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.parameter, "query:q")

    def test_removed_request_body_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object"})}})
        cand_op = _body_op({"type": "object"})
        del cand_op["requestBody"]
        report = compare_openapi(base, _doc({"/a": {"post": cand_op}}))
        self.assertTrue(_find(report, "request_body_removed").breaking)

    def test_removed_media_type_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}},
        }}})}})
        cand = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
        }}})}})
        change = _find(compare_openapi(base, cand), "media_type_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.media_type, "application/xml")


class TestNewlyRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op([])}})
        cand = _doc({"/a": {"get": _get_op([{"name": "k", "in": "header", "required": True, "schema": {"type": "string"}}])}})
        report = compare_openapi(base, cand)
        change = _find(report, "parameter_added_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.parameter, "header:k")
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_that_became_required_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op([{"name": "q", "in": "query", "schema": {"type": "string"}}])}})
        cand = _doc({"/a": {"get": _get_op([{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])}})
        change = _find(compare_openapi(base, cand), "parameter_required")
        self.assertTrue(change.breaking)

    def test_path_parameter_is_always_required(self) -> None:
        base = _doc({"/a/{id}": {"get": _get_op([])}})
        cand = _doc({"/a/{id}": {"get": _get_op([{"name": "id", "in": "path", "schema": {"type": "string"}}])}})
        change = _find(compare_openapi(base, cand), "parameter_added_required")
        self.assertTrue(change.breaking)

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op([])}})
        cand = _doc({"/a": {"get": _get_op([{"name": "q", "in": "query", "schema": {"type": "string"}}])}})
        report = compare_openapi(base, cand)
        self.assertFalse(_find(report, "parameter_added_optional").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_that_became_optional_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op([{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])}})
        cand = _doc({"/a": {"get": _get_op([{"name": "q", "in": "query", "schema": {"type": "string"}}])}})
        report = compare_openapi(base, cand)
        self.assertFalse(_find(report, "parameter_optional").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_enum_added_where_none_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op([{"name": "sort", "in": "query", "schema": {"type": "string"}}])}})
        cand = _doc({"/a": {"get": _get_op([{"name": "sort", "in": "query", "schema": {
            "type": "string", "enum": ["asc", "desc"]}}])}})
        change = _find(compare_openapi(base, cand), "parameter_enum_narrowed")
        self.assertTrue(change.breaking)

    def test_parameter_type_change_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op([{"name": "limit", "in": "query", "schema": {"type": "integer"}}])}})
        cand = _doc({"/a": {"get": _get_op([{"name": "limit", "in": "query", "schema": {"type": "string"}}])}})
        change = _find(compare_openapi(base, cand), "parameter_type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.parameter, "query:limit")


class TestAdditiveOptionalFields(unittest.TestCase):
    def test_added_optional_request_field_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {"name": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "name": {"type": "string"}, "nick": {"type": "string"}}})}})
        report = compare_openapi(base, cand)
        change = _find(report, "field_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.field, "nick")
        self.assertFalse(report.has_breaking_changes)

    def test_added_response_property_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object", "properties": {"id": {"type": "string"}}}}}}})}})
        cand = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object", "properties": {
                "id": {"type": "string"}, "created": {"type": "string"}}}}}}})}})
        report = compare_openapi(base, cand)
        self.assertFalse(_find(report, "field_added").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_added_path_method_status_and_media_type_are_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op()}})
        cand = _doc({
            "/a": {"get": _get_op(responses={"200": {"description": "ok"}, "202": {"description": "queued"}}),
                   "put": _get_op()},
            "/b": {"get": _get_op()},
        })
        report = compare_openapi(base, cand)
        self.assertEqual(
            _kinds(report),
            ["status_added", "operation_added", "path_added"],
        )
        self.assertTrue(all(not change.breaking for change in report.changes))
        self.assertFalse(report.has_breaking_changes)

    def test_added_media_type_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}}}}})}})
        cand = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "text/csv": {"schema": {"type": "string"}}}}})}})
        change = _find(compare_openapi(base, cand), "media_type_added")
        self.assertFalse(change.breaking)

    def test_identical_documents_have_no_changes(self) -> None:
        doc = _doc({"/a": {"post": _body_op({"type": "object", "properties": {"x": {"type": "string"}}})}})
        report = compare_openapi(doc, copy.deepcopy(doc))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestNestedSchemaDiffs(unittest.TestCase):
    def test_nested_request_field_newly_required_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "owner": {"type": "object", "properties": {"name": {"type": "string"}, "zip": {"type": "string"}}},
        }})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "owner": {"type": "object", "properties": {"name": {"type": "string"}, "zip": {"type": "string"}},
                      "required": ["zip"]},
        }})}})
        report = compare_openapi(base, cand)
        change = _find(report, "field_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "owner.zip")

    def test_nested_response_field_removed_inside_array_items_is_breaking(self) -> None:
        def schema(items_props: dict) -> dict:
            return {"type": "array", "items": {"type": "object", "properties": items_props}}

        base = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": schema({"tag": {"type": "string"}, "rank": {"type": "integer"}})}}}})}})
        cand = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": schema({"tag": {"type": "string"}})}}}})}})
        change = _find(compare_openapi(base, cand), "field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "[].rank")

    def test_nested_enum_narrowed_in_request_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {"meta": {
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red", "green", "blue"]}}}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {"meta": {
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red", "green"]}}}}})}})
        change = _find(compare_openapi(base, cand), "field_enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "meta.color")

    def test_local_refs_are_resolved_in_both_documents(self) -> None:
        components = {"schemas": {"Pet": {"type": "object", "properties": {"id": {"type": "integer"}}}}}
        base = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"$ref": "#/components/schemas/Pet"}}}}})}}, components)
        cand_components = {"schemas": {"Pet": {"type": "object", "properties": {"id": {"type": "string"}}}}}
        cand = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"$ref": "#/components/schemas/Pet"}}}}})}}, cand_components)
        report = compare_openapi(base, cand)
        change = _find(report, "field_type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "id")

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        components = {"schemas": {"Node": node}}
        base = _doc({"/a": {"post": _body_op({"$ref": "#/components/schemas/Node"})}}, components)
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), ["field_added"])


class TestEnumWidthAndBodyRules(unittest.TestCase):
    def test_request_enum_gained_value_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["a", "b"]}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["a", "b", "c"]}}})}})
        report = compare_openapi(base, cand)
        change = _find(report, "field_enum_widened")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_removed_altogether_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["a", "b"]}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "kind": {"type": "string"}}})}})
        report = compare_openapi(base, cand)
        self.assertFalse(_find(report, "field_enum_widened").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_added_where_none_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "kind": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["a"]}}})}})
        change = _find(compare_openapi(base, cand), "field_enum_narrowed")
        self.assertTrue(change.breaking)

    def test_request_field_type_change_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "count": {"type": "integer"}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "count": {"type": "string"}}})}})
        change = _find(compare_openapi(base, cand), "field_type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "count")

    def test_response_property_type_change_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object", "properties": {"n": {"type": "integer"}}}}}}})}})
        cand = _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object", "properties": {"n": {"type": "number"}}}}}}})}})
        change = _find(compare_openapi(base, cand), "field_type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.status, "200")

    def test_response_enum_narrowed_is_breaking(self) -> None:
        def resp(values: list) -> dict:
            return _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
                "application/json": {"schema": {"type": "object", "properties": {
                    "state": {"type": "string", "enum": values}}}}}}})}})

        report = compare_openapi(resp(["on", "off"]), resp(["on"]))
        change = _find(report, "field_enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "state")

    def test_response_enum_widened_is_non_breaking(self) -> None:
        def resp(values: list) -> dict:
            return _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
                "application/json": {"schema": {"type": "object", "properties": {
                    "state": {"type": "string", "enum": values}}}}}}})}})

        report = compare_openapi(resp(["on"]), resp(["on", "off"]))
        self.assertFalse(_find(report, "field_enum_widened").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_field_newly_required_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {"name": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {"name": {"type": "string"}},
                                              "required": ["name"]})}})
        change = _find(compare_openapi(base, cand), "field_required")
        self.assertTrue(change.breaking)

    def test_request_field_became_optional_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {"name": {"type": "string"}},
                                              "required": ["name"]})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {"name": {"type": "string"}}})}})
        report = compare_openapi(base, cand)
        self.assertFalse(_find(report, "field_optional").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_response_field_became_optional_is_breaking(self) -> None:
        def resp(required: list | None) -> dict:
            schema: dict = {"type": "object", "properties": {"id": {"type": "string"}}}
            if required is not None:
                schema["required"] = required
            return _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
                "application/json": {"schema": schema}}}})}})

        change = _find(compare_openapi(resp(["id"]), resp(None)), "field_optional")
        self.assertTrue(change.breaking)

    def test_response_field_became_required_is_non_breaking(self) -> None:
        def resp(required: list | None) -> dict:
            schema: dict = {"type": "object", "properties": {"id": {"type": "string"}}}
            if required is not None:
                schema["required"] = required
            return _doc({"/a": {"get": _get_op(responses={"200": {"description": "ok", "content": {
                "application/json": {"schema": schema}}}})}})

        report = compare_openapi(resp(None), resp(["id"]))
        self.assertFalse(_find(report, "field_required").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_became_required_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object"}, required=False)}})
        cand = _doc({"/a": {"post": _body_op({"type": "object"}, required=True)}})
        change = _find(compare_openapi(base, cand), "request_body_required")
        self.assertTrue(change.breaking)

    def test_request_body_became_optional_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": _body_op({"type": "object"}, required=True)}})
        cand = _doc({"/a": {"post": _body_op({"type": "object"}, required=False)}})
        report = compare_openapi(base, cand)
        self.assertFalse(_find(report, "request_body_optional").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_added_required_is_breaking(self) -> None:
        base = _doc({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/a": {"post": _body_op({"type": "object"}, required=True)}})
        self.assertTrue(_find(compare_openapi(base, cand), "request_body_added_required").breaking)

    def test_request_body_added_optional_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/a": {"post": _body_op({"type": "object"}, required=False)}})
        self.assertFalse(_find(compare_openapi(base, cand), "request_body_added_optional").breaking)


class TestReportContract(unittest.TestCase):
    def _mixed_pair(self) -> tuple[dict, dict]:
        base = _doc({
            "/z": {"get": _get_op([{"name": "b", "in": "query", "schema": {"type": "string"}}]),
                   "delete": _get_op()},
            "/a": {"post": _body_op({"type": "object", "properties": {"x": {"type": "string"}}})},
        })
        cand = _doc({
            "/z": {"get": _get_op([{"name": "b", "in": "query", "required": True, "schema": {"type": "string"}},
                                   {"name": "a", "in": "header", "schema": {"type": "string"}}])},
            "/a": {"post": _body_op({"type": "object", "properties": {"x": {"type": "string"}, "y": {"type": "string"}}})},
            "/m": {"get": _get_op()},
        })
        return base, cand

    def test_changes_are_sorted_and_independent_of_key_order(self) -> None:
        base, cand = self._mixed_pair()
        report = compare_openapi(base, cand)
        paths = [change.path for change in report.changes]
        self.assertEqual(paths, sorted(paths))
        reordered_base = dict(reversed(list(base["paths"].items())))
        reordered = compare_openapi(_doc(reordered_base), cand)
        self.assertEqual(report.changes, reordered.changes)

    def test_repeated_comparison_is_identical(self) -> None:
        base, cand = self._mixed_pair()
        self.assertEqual(compare_openapi(base, cand), compare_openapi(base, cand))

    def test_gate_verdict_and_to_dict(self) -> None:
        base, cand = self._mixed_pair()
        report = compare_openapi(base, cand)
        self.assertIs(report.has_breaking_changes, True)
        self.assertTrue(all(change.breaking for change in report.breaking_changes))
        payload = report.to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(len(payload["changes"]), len(report.changes))

    def test_non_mapping_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi("{}", _doc({}))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
