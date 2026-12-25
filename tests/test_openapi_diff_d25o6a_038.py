import copy
import unittest

from repo_ready.openapi_diff_d25o6a_038 import (
    BREAKING_KINDS,
    NON_BREAKING_KINDS,
    diff_openapi,
    has_breaking_changes,
)


def _doc(paths=None, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        doc["components"] = components
    return doc


def _json_op(schema, *, required=False, status="200"):
    """A POST operation with a JSON request body and a JSON response."""
    return {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        },
        "responses": {
            status: {"description": "ok", "content": {"application/json": {"schema": {"type": "object"}}}},
        },
    }


def _get_with_response(schema):
    return {
        "get": {
            "responses": {
                "200": {"description": "ok", "content": {"application/json": {"schema": schema}}}
            }
        }
    }


def _kinds(report):
    return [(change.kind, change.breaking) for change in report.changes]


def _find(report, kind):
    matches = [change for change in report.changes if change.kind == kind]
    if len(matches) != 1:
        raise AssertionError(f"expected one {kind!r}, got {_kinds(report)}")
    return matches[0]


class _Base(unittest.TestCase):
    def assertOnlyKind(self, report, kind, breaking):
        self.assertEqual(_kinds(report), [(kind, breaking)])
        self.assertEqual(report.has_breaking_changes, breaking)


class TestBreakingRemovals(_Base):
    def test_removed_path_is_breaking(self):
        base = _doc({"/users": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "path_removed", True)
        change = report.changes[0]
        self.assertEqual((change.path, change.method, change.location), ("/users", None, "path"))

    def test_removed_method_is_breaking(self):
        base = _doc({"/users": {"get": {}, "post": {}}})
        cand = _doc({"/users": {"get": {}}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "method_removed", True)
        self.assertEqual(report.changes[0].method, "post")

    def test_removed_status_code_is_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "no"}}}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "status_removed", True)
        self.assertEqual(report.changes[0].name, "404")

    def test_removed_response_property_is_breaking(self):
        base = _doc({"/a": _get_with_response({
            "type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})})
        cand = _doc({"/a": _get_with_response({
            "type": "object", "properties": {"id": {"type": "string"}}})})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "response_property_removed", True)
        self.assertEqual(report.changes[0].name, "name")


class TestNewlyRequired(_Base):
    def test_new_required_query_parameter_is_breaking(self):
        base = _doc({"/a": {"get": {"parameters": []}}})
        cand = _doc({"/a": {"get": {"parameters": [
            {"name": "tenant", "in": "query", "required": True, "schema": {"type": "string"}}]}}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "required_parameter_added", True)
        self.assertEqual(report.changes[0].name, "tenant")
        self.assertEqual(report.changes[0].location, "query")

    def test_optional_parameter_that_became_required_is_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}]}}})
        cand = _doc({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}]}}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "parameter_became_required", True)

    def test_new_required_request_field_is_breaking(self):
        base = _doc({"/a": {"post": _json_op({"type": "object", "properties": {"a": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _json_op({
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["b"],
        })}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "request_field_required_added", True)
        self.assertEqual(report.changes[0].name, "b")

    def test_existing_request_field_that_became_required_is_breaking(self):
        base = _doc({"/a": {"post": _json_op({"type": "object", "properties": {"a": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _json_op({
            "type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]})}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "request_field_became_required", True)

    def test_request_body_that_became_required_is_breaking(self):
        base = _doc({"/a": {"post": _json_op({"type": "object"}, required=False)}})
        cand = _doc({"/a": {"post": _json_op({"type": "object"}, required=True)}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "request_body_became_required", True)


class TestAdditiveNonBreaking(_Base):
    def test_added_path_is_non_breaking(self):
        report = diff_openapi(_doc({}), _doc({"/new": {"get": {}}}))
        self.assertOnlyKind(report, "path_added", False)

    def test_added_method_is_non_breaking(self):
        report = diff_openapi(_doc({"/a": {"get": {}}}), _doc({"/a": {"get": {}, "delete": {}}}))
        self.assertOnlyKind(report, "method_added", False)

    def test_added_status_code_is_non_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}, "503": {"description": "busy"}}}}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "status_added", False)

    def test_added_response_property_is_non_breaking(self):
        base = _doc({"/a": _get_with_response({"type": "object", "properties": {"id": {"type": "string"}}})})
        cand = _doc({"/a": _get_with_response({
            "type": "object", "properties": {"id": {"type": "string"}, "extra": {"type": "integer"}}})})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "response_property_added", False)

    def test_added_optional_parameter_is_non_breaking(self):
        base = _doc({"/a": {"get": {}}})
        cand = _doc({"/a": {"get": {"parameters": [{"name": "page", "in": "query", "schema": {"type": "integer"}}]}}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "parameter_added", False)

    def test_removed_parameter_is_non_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [{"name": "page", "in": "query", "schema": {"type": "integer"}}]}}})
        report = diff_openapi(base, _doc({"/a": {"get": {}}}))
        self.assertOnlyKind(report, "parameter_removed", False)

    def test_parameter_that_became_optional_is_non_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}]}}})
        cand = _doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}]}}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "parameter_became_optional", False)

    def test_added_optional_request_field_is_non_breaking(self):
        base = _doc({"/a": {"post": _json_op({"type": "object", "properties": {"a": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _json_op({
            "type": "object", "properties": {"a": {"type": "string"}, "note": {"type": "string"}}})}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "request_field_added", False)
        self.assertEqual(report.changes[0].name, "note")

    def test_request_field_that_became_optional_is_non_breaking(self):
        base = _doc({"/a": {"post": _json_op({
            "type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]})}})
        cand = _doc({"/a": {"post": _json_op({"type": "object", "properties": {"a": {"type": "string"}}})}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "request_field_became_optional", False)

    def test_removed_request_field_is_non_breaking(self):
        base = _doc({"/a": {"post": _json_op({
            "type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _json_op({"type": "object", "properties": {"a": {"type": "string"}}})}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "request_field_removed", False)

    def test_removed_request_body_is_non_breaking(self):
        base = _doc({"/a": {"post": _json_op({"type": "object"})}})
        cand = _doc({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "request_body_removed", False)

    def test_added_optional_request_body_is_non_breaking(self):
        base = _doc({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/a": {"post": _json_op({"type": "object"}, required=False)}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "request_body_added", False)

    def test_response_property_that_became_required_is_non_breaking(self):
        base = _doc({"/a": _get_with_response({"type": "object", "properties": {"id": {"type": "string"}}})})
        cand = _doc({"/a": _get_with_response({
            "type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "response_property_became_required", False)

    def test_identical_documents_have_no_changes(self):
        base = _doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}]}}})
        report = diff_openapi(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestTypeAndEnumChanges(_Base):
    def test_request_field_type_change_is_breaking(self):
        base = _doc({"/a": {"post": _json_op({"type": "object", "properties": {"n": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _json_op({"type": "object", "properties": {"n": {"type": "integer"}}})}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "type_changed", True)
        self.assertEqual(report.changes[0].name, "n")

    def test_parameter_type_change_is_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}]}}})
        cand = _doc({"/a": {"get": {"parameters": [{"name": "limit", "in": "query", "schema": {"type": "string"}}]}}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "type_changed", True)
        self.assertEqual(report.changes[0].name, "limit")
        self.assertEqual(report.changes[0].location, "query")

    def test_response_property_type_change_is_breaking(self):
        base = _doc({"/a": _get_with_response({"type": "object", "properties": {"id": {"type": "string"}}})})
        cand = _doc({"/a": _get_with_response({"type": "object", "properties": {"id": {"type": "integer"}}})})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "type_changed", True)

    def test_enum_added_to_parameter_without_enum_is_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string"}}]}}})
        cand = _doc({"/a": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}]}}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "enum_added", True)

    def test_enum_added_to_request_field_without_enum_is_breaking(self):
        base = _doc({"/a": {"post": _json_op({"type": "object", "properties": {"color": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _json_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue"]}}})}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "enum_added", True)

    def test_request_enum_that_gained_a_value_is_non_breaking(self):
        base = _doc({"/a": {"post": _json_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue"]}}})}})
        cand = _doc({"/a": {"post": _json_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue", "green"]}}})}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "enum_extended", False)
        self.assertIn("green", report.changes[0].message)

    def test_request_enum_that_lost_a_value_is_breaking(self):
        base = _doc({"/a": {"post": _json_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue", "green"]}}})}})
        cand = _doc({"/a": {"post": _json_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue"]}}})}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "enum_narrowed", True)
        self.assertIn("green", report.changes[0].message)

    def test_response_enum_that_lost_a_value_is_breaking(self):
        base = _doc({"/a": _get_with_response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["on", "off", "unknown"]}}})})
        cand = _doc({"/a": _get_with_response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["on", "off"]}}})})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "enum_narrowed", True)

    def test_response_enum_that_gained_a_value_is_non_breaking(self):
        base = _doc({"/a": _get_with_response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["on", "off"]}}})})
        cand = _doc({"/a": _get_with_response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["on", "off", "unknown"]}}})})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "enum_extended", False)

    def test_enum_removed_is_non_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}]}}})
        cand = _doc({"/a": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string"}}]}}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "enum_removed", False)


class TestNestedSchemas(_Base):
    def test_nested_object_field_required_is_breaking_with_dotted_name(self):
        base = _doc({"/a": {"post": _json_op({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}}}}})}})
        cand = _doc({"/a": {"post": _json_op({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}},
                        "required": ["zip"]}}})}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "request_field_became_required", True)
        self.assertEqual(report.changes[0].name, "address.zip")

    def test_array_item_type_change_is_breaking(self):
        base = _doc({"/a": {"post": _json_op({"type": "object", "properties": {
            "tags": {"type": "array", "items": {"type": "string"}}}})}})
        cand = _doc({"/a": {"post": _json_op({"type": "object", "properties": {
            "tags": {"type": "array", "items": {"type": "integer"}}}})}})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "type_changed", True)
        self.assertEqual(report.changes[0].name, "tags[]")

    def test_nested_response_property_removed_is_breaking(self):
        base = _doc({"/a": _get_with_response({"type": "object", "properties": {"user": {
            "type": "object", "properties": {"id": {"type": "string"}, "email": {"type": "string"}}}}})})
        cand = _doc({"/a": _get_with_response({"type": "object", "properties": {"user": {
            "type": "object", "properties": {"id": {"type": "string"}}}}})})
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "response_property_removed", True)
        self.assertEqual(report.changes[0].name, "user.email")

    def test_refs_are_resolved_before_comparing(self):
        components = {"schemas": {"User": {"type": "object", "properties": {"id": {"type": "string"}}}}}
        base = _doc({"/a": _get_with_response({"$ref": "#/components/schemas/User"})}, components)
        changed = {"schemas": {"User": {"type": "object", "properties": {}}}}
        cand = _doc({"/a": _get_with_response({"$ref": "#/components/schemas/User"})}, changed)
        report = diff_openapi(base, cand)
        self.assertOnlyKind(report, "response_property_removed", True)

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"id": {"type": "string"}}}
        node["properties"]["child"] = {"$ref": "#/components/schemas/Node"}
        components = {"schemas": {"Node": node}}
        base = _doc({"/a": _get_with_response({"$ref": "#/components/schemas/Node"})}, components)
        report = diff_openapi(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())

    def test_external_ref_is_rejected(self):
        base = _doc({"/a": _get_with_response({"$ref": "other.yaml#/Thing"})})
        with self.assertRaises(ValueError):
            diff_openapi(base, base)


class TestReportContract(_Base):
    def test_changes_are_sorted_and_independent_of_key_order(self):
        base = _doc({
            "/b": {"get": {}, "post": {}},
            "/a": {"put": {}, "get": {}},
        })
        cand = _doc({"/b": {"get": {}}, "/c": {}})
        forward = diff_openapi(base, cand)
        reversed_base = _doc({"/a": {"get": {}, "put": {}}, "/b": {"post": {}, "get": {}}})
        reversed_cand = _doc({"/c": {}, "/b": {"get": {}}})
        backward = diff_openapi(reversed_base, reversed_cand)
        self.assertEqual(forward.changes, backward.changes)
        paths = [change.path for change in forward.changes]
        self.assertEqual(paths, sorted(paths))

    def test_gate_verdict_and_partitions(self):
        base = _doc({"/a": {"get": {}}, "/b": {"get": {}}})
        cand = _doc({"/a": {"get": {}}, "/c": {"get": {}}})
        report = diff_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual([c.kind for c in report.breaking_changes], ["path_removed"])
        self.assertEqual([c.kind for c in report.non_breaking_changes], ["path_added"])
        self.assertTrue(has_breaking_changes(base, cand))
        self.assertFalse(has_breaking_changes(base, base))

    def test_to_dict_carries_verdict_and_changes(self):
        report = diff_openapi(_doc({"/a": {"get": {}}}), _doc({}))
        data = report.to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "path_removed")

    def test_every_kind_is_classified_once(self):
        self.assertFalse(BREAKING_KINDS & NON_BREAKING_KINDS)

    def test_non_mapping_input_is_rejected(self):
        with self.assertRaises(TypeError):
            diff_openapi("{}", _doc())


if __name__ == "__main__":
    unittest.main()
