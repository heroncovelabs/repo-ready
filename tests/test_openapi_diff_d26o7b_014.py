import copy
import json
import unittest

from repo_ready.openapi_diff_d26o7b_014 import (
    CHANGE_KINDS,
    KIND_BREAKING,
    ChangeRecord,
    OpenApiDiffReport,
    diff_openapi,
)

JSON_BODY = "application/json"


def doc(paths, components=None):
    out = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        out["components"] = components
    return out


def get_op(params=None, body=None, responses=None):
    op = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if params is not None:
        op["parameters"] = params
    if body is not None:
        op["requestBody"] = body
    return op


def json_body(schema, required=None):
    body = {"content": {JSON_BODY: {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def json_response(schema, code="200"):
    return {code: {"description": "ok", "content": {JSON_BODY: {"schema": schema}}}}


def base_and_cand(base_paths, cand_paths):
    return doc(base_paths), doc(cand_paths)


def find(report, kind):
    """Return the one change of ``kind``; fail if there is not exactly one."""
    matches = [c for c in report.changes if c.kind == kind]
    if len(matches) != 1:
        raise AssertionError(f"expected one {kind!r}, got {report.changes}")
    return matches[0]


def kinds(report):
    return sorted(c.kind for c in report.changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_endpoint_is_breaking(self):
        base, cand = base_and_cand({"/a": {"get": get_op()}, "/b": {"get": get_op()}}, {"/a": {"get": get_op()}})
        report = diff_openapi(base, cand)
        change = find(report, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/b")
        self.assertIsNone(change.method)
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base, cand = base_and_cand(
            {"/a": {"get": get_op(), "delete": get_op()}}, {"/a": {"get": get_op()}}
        )
        change = find(diff_openapi(base, cand), "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/a", "delete"))

    def test_removed_status_code_is_breaking(self):
        base, cand = base_and_cand(
            {"/a": {"get": get_op(responses={"200": {"description": "ok"}, "404": {"description": "no"}})}},
            {"/a": {"get": get_op(responses={"200": {"description": "ok"}})}},
        )
        change = find(diff_openapi(base, cand), "status_code_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "response:404")

    def test_removed_response_property_is_breaking(self):
        base_schema = {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}}
        cand_schema = {"type": "object", "properties": {"id": {"type": "string"}}}
        base, cand = base_and_cand(
            {"/a": {"get": get_op(responses=json_response(base_schema))}},
            {"/a": {"get": get_op(responses=json_response(cand_schema))}},
        )
        report = diff_openapi(base, cand)
        change = find(report, "response_field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, f"{JSON_BODY}:name")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_media_type_is_breaking(self):
        base_resp = {"200": {"description": "ok", "content": {JSON_BODY: {}, "text/csv": {}}}}
        cand_resp = {"200": {"description": "ok", "content": {JSON_BODY: {}}}}
        base, cand = base_and_cand({"/a": {"get": get_op(responses=base_resp)}}, {"/a": {"get": get_op(responses=cand_resp)}})
        change = find(diff_openapi(base, cand), "media_type_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "text/csv")

    def test_removed_parameter_is_breaking(self):
        p = {"name": "q", "in": "query", "schema": {"type": "string"}}
        base, cand = base_and_cand({"/a": {"get": get_op(params=[p])}}, {"/a": {"get": get_op(params=[])}})
        change = find(diff_openapi(base, cand), "parameter_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "q")

    def test_removed_request_field_is_breaking(self):
        base_schema = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
        cand_schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body(base_schema))}},
            {"/a": {"post": get_op(body=json_body(cand_schema))}},
        )
        change = find(diff_openapi(base, cand), "request_field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, f"{JSON_BODY}:b")

    def test_removed_request_body_is_breaking(self):
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body({"type": "object"}))}},
            {"/a": {"post": get_op()}},
        )
        change = find(diff_openapi(base, cand), "request_body_removed")
        self.assertTrue(change.breaking)


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        p = {"name": "key", "in": "header", "required": True, "schema": {"type": "string"}}
        base, cand = base_and_cand({"/a": {"get": get_op()}}, {"/a": {"get": get_op(params=[p])}})
        change = find(diff_openapi(base, cand), "parameter_added_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "parameter:header")

    def test_optional_parameter_became_required_is_breaking(self):
        before = {"name": "q", "in": "query", "schema": {"type": "string"}}
        after = {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}
        base, cand = base_and_cand({"/a": {"get": get_op(params=[before])}}, {"/a": {"get": get_op(params=[after])}})
        change = find(diff_openapi(base, cand), "parameter_became_required")
        self.assertTrue(change.breaking)

    def test_path_parameter_is_required_by_default(self):
        before = {"name": "id", "in": "path", "schema": {"type": "string"}}
        after = {"name": "id", "in": "path", "required": False, "schema": {"type": "string"}}
        base, cand = base_and_cand({"/a/{id}": {"get": get_op(params=[before])}}, {"/a/{id}": {"get": get_op(params=[after])}})
        # A path parameter stays required whatever its flag says, so nothing changes.
        self.assertEqual(diff_openapi(base, cand).changes, ())

    def test_new_required_request_field_is_breaking(self):
        base_schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        cand_schema = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "required": ["b"]}
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body(base_schema))}},
            {"/a": {"post": get_op(body=json_body(cand_schema))}},
        )
        change = find(diff_openapi(base, cand), "request_field_added_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, f"{JSON_BODY}:b")

    def test_existing_request_field_became_required_is_breaking(self):
        base_schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        cand_schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body(base_schema))}},
            {"/a": {"post": get_op(body=json_body(cand_schema))}},
        )
        change = find(diff_openapi(base, cand), "request_field_became_required")
        self.assertTrue(change.breaking)

    def test_request_body_added_required_is_breaking(self):
        base, cand = base_and_cand(
            {"/a": {"post": get_op()}},
            {"/a": {"post": get_op(body=json_body({"type": "object"}, required=True))}},
        )
        change = find(diff_openapi(base, cand), "request_body_added_required")
        self.assertTrue(change.breaking)

    def test_request_body_became_required_is_breaking(self):
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body({"type": "object"}, required=False))}},
            {"/a": {"post": get_op(body=json_body({"type": "object"}, required=True))}},
        )
        change = find(diff_openapi(base, cand), "request_body_became_required")
        self.assertTrue(change.breaking)
        self.assertTrue(diff_openapi(base, cand).has_breaking_changes)


class TestAdditiveNonBreaking(unittest.TestCase):
    def assert_only_non_breaking(self, base, cand, kind):
        report = diff_openapi(base, cand)
        change = find(report, kind)
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)
        return change

    def test_added_optional_request_field_is_non_breaking(self):
        base_schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        cand_schema = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}}
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body(base_schema))}},
            {"/a": {"post": get_op(body=json_body(cand_schema))}},
        )
        change = self.assert_only_non_breaking(base, cand, "request_field_added_optional")
        self.assertEqual(change.target, f"{JSON_BODY}:b")

    def test_added_optional_parameter_is_non_breaking(self):
        p = {"name": "page", "in": "query", "schema": {"type": "integer"}}
        base, cand = base_and_cand({"/a": {"get": get_op()}}, {"/a": {"get": get_op(params=[p])}})
        self.assert_only_non_breaking(base, cand, "parameter_added_optional")

    def test_added_path_is_non_breaking(self):
        base, cand = base_and_cand({"/a": {"get": get_op()}}, {"/a": {"get": get_op()}, "/b": {"get": get_op()}})
        change = self.assert_only_non_breaking(base, cand, "path_added")
        self.assertEqual(change.path, "/b")

    def test_added_method_is_non_breaking(self):
        base, cand = base_and_cand({"/a": {"get": get_op()}}, {"/a": {"get": get_op(), "put": get_op()}})
        change = self.assert_only_non_breaking(base, cand, "operation_added")
        self.assertEqual(change.method, "put")

    def test_added_status_code_is_non_breaking(self):
        base, cand = base_and_cand(
            {"/a": {"get": get_op()}},
            {"/a": {"get": get_op(responses={"200": {"description": "ok"}, "202": {"description": "queued"}})}},
        )
        change = self.assert_only_non_breaking(base, cand, "status_code_added")
        self.assertEqual(change.location, "response:202")

    def test_added_response_property_is_non_breaking(self):
        base_schema = {"type": "object", "properties": {"id": {"type": "string"}}}
        cand_schema = {"type": "object", "properties": {"id": {"type": "string"}, "createdAt": {"type": "string"}}}
        base, cand = base_and_cand(
            {"/a": {"get": get_op(responses=json_response(base_schema))}},
            {"/a": {"get": get_op(responses=json_response(cand_schema))}},
        )
        self.assert_only_non_breaking(base, cand, "response_field_added")

    def test_added_request_body_optional_is_non_breaking(self):
        base, cand = base_and_cand(
            {"/a": {"post": get_op()}},
            {"/a": {"post": get_op(body=json_body({"type": "object"}, required=False))}},
        )
        self.assert_only_non_breaking(base, cand, "request_body_added_optional")

    def test_added_response_media_type_is_non_breaking(self):
        base_resp = {"200": {"description": "ok", "content": {JSON_BODY: {}}}}
        cand_resp = {"200": {"description": "ok", "content": {JSON_BODY: {}, "text/csv": {}}}}
        base, cand = base_and_cand({"/a": {"get": get_op(responses=base_resp)}}, {"/a": {"get": get_op(responses=cand_resp)}})
        change = self.assert_only_non_breaking(base, cand, "media_type_added")
        self.assertEqual(change.target, "text/csv")

    def test_response_field_became_required_is_non_breaking(self):
        base_schema = {"type": "object", "properties": {"id": {"type": "string"}}}
        cand_schema = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
        base, cand = base_and_cand(
            {"/a": {"get": get_op(responses=json_response(base_schema))}},
            {"/a": {"get": get_op(responses=json_response(cand_schema))}},
        )
        self.assert_only_non_breaking(base, cand, "response_field_became_required")

    def test_parameter_became_optional_is_non_breaking(self):
        before = {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}
        after = {"name": "q", "in": "query", "required": False, "schema": {"type": "string"}}
        base, cand = base_and_cand({"/a": {"get": get_op(params=[before])}}, {"/a": {"get": get_op(params=[after])}})
        self.assert_only_non_breaking(base, cand, "parameter_became_optional")

    def test_request_field_became_optional_is_non_breaking(self):
        base_schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
        cand_schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body(base_schema))}},
            {"/a": {"post": get_op(body=json_body(cand_schema))}},
        )
        self.assert_only_non_breaking(base, cand, "request_field_became_optional")

    def test_request_body_became_optional_is_non_breaking(self):
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body({"type": "object"}, required=True))}},
            {"/a": {"post": get_op(body=json_body({"type": "object"}, required=False))}},
        )
        self.assert_only_non_breaking(base, cand, "request_body_became_optional")

    def test_identical_documents_have_no_changes(self):
        paths = {"/a": {"get": get_op(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}])}}
        report = diff_openapi(doc(paths), doc(copy.deepcopy(paths)))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestEnums(unittest.TestCase):
    def test_request_enum_gained_value_is_non_breaking(self):
        before = {"type": "string", "enum": ["a", "b"]}
        after = {"type": "string", "enum": ["a", "b", "c"]}
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body({"type": "object", "properties": {"k": before}}))}},
            {"/a": {"post": get_op(body=json_body({"type": "object", "properties": {"k": after}}))}},
        )
        report = diff_openapi(base, cand)
        change = find(report, "enum_widened")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_removed_altogether_is_non_breaking(self):
        before = {"type": "string", "enum": ["a", "b"]}
        after = {"type": "string"}
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body({"type": "object", "properties": {"k": before}}))}},
            {"/a": {"post": get_op(body=json_body({"type": "object", "properties": {"k": after}}))}},
        )
        report = diff_openapi(base, cand)
        change = find(report, "enum_removed")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_enum_added_to_request_field_that_had_none_is_breaking(self):
        before = {"type": "string"}
        after = {"type": "string", "enum": ["a"]}
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body({"type": "object", "properties": {"k": before}}))}},
            {"/a": {"post": get_op(body=json_body({"type": "object", "properties": {"k": after}}))}},
        )
        change = find(diff_openapi(base, cand), "enum_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, f"{JSON_BODY}:k")

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        before = {"name": "sort", "in": "query", "schema": {"type": "string"}}
        after = {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}
        base, cand = base_and_cand({"/a": {"get": get_op(params=[before])}}, {"/a": {"get": get_op(params=[after])}})
        change = find(diff_openapi(base, cand), "enum_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "sort")

    def test_narrowed_request_enum_is_breaking(self):
        before = {"name": "status", "in": "query", "schema": {"type": "string", "enum": ["open", "closed", "all"]}}
        after = {"name": "status", "in": "query", "schema": {"type": "string", "enum": ["open", "closed"]}}
        base, cand = base_and_cand({"/a": {"get": get_op(params=[before])}}, {"/a": {"get": get_op(params=[after])}})
        change = find(diff_openapi(base, cand), "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertIn('"all"', change.detail)

    def test_narrowed_response_enum_is_breaking(self):
        before = {"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off", "unknown"]}}}
        after = {"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}}}
        base, cand = base_and_cand(
            {"/a": {"get": get_op(responses=json_response(before))}},
            {"/a": {"get": get_op(responses=json_response(after))}},
        )
        report = diff_openapi(base, cand)
        change = find(report, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, f"{JSON_BODY}:state")
        self.assertTrue(report.has_breaking_changes)

    def test_widened_response_enum_is_non_breaking(self):
        before = {"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}}
        after = {"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}}}
        base, cand = base_and_cand(
            {"/a": {"get": get_op(responses=json_response(before))}},
            {"/a": {"get": get_op(responses=json_response(after))}},
        )
        report = diff_openapi(base, cand)
        self.assertFalse(find(report, "enum_widened").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_enum_is_non_breaking(self):
        before = {"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}}}
        after = {"type": "object", "properties": {"state": {"type": "string"}}}
        base, cand = base_and_cand(
            {"/a": {"get": get_op(responses=json_response(before))}},
            {"/a": {"get": get_op(responses=json_response(after))}},
        )
        self.assertFalse(find(diff_openapi(base, cand), "enum_removed").breaking)

    def test_enum_values_compare_as_json_not_hash(self):
        before = {"type": "array", "items": {"type": "object", "enum": [{"x": 1}]}}
        after = {"type": "array", "items": {"type": "object", "enum": [{"x": 1}, {"x": 2}]}}
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body(before))}},
            {"/a": {"post": get_op(body=json_body(after))}},
        )
        self.assertEqual(kinds(diff_openapi(base, cand)), ["enum_widened"])


class TestTypeChanges(unittest.TestCase):
    def test_changed_request_field_type_is_breaking(self):
        before = {"type": "object", "properties": {"n": {"type": "string"}}}
        after = {"type": "object", "properties": {"n": {"type": "integer"}}}
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body(before))}},
            {"/a": {"post": get_op(body=json_body(after))}},
        )
        change = find(diff_openapi(base, cand), "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, f"{JSON_BODY}:n")

    def test_changed_response_type_is_breaking(self):
        base, cand = base_and_cand(
            {"/a": {"get": get_op(responses=json_response({"type": "integer"}))}},
            {"/a": {"get": get_op(responses=json_response({"type": "string"}))}},
        )
        self.assertTrue(find(diff_openapi(base, cand), "type_changed").breaking)

    def test_changed_parameter_type_is_breaking(self):
        before = {"name": "limit", "in": "query", "schema": {"type": "integer"}}
        after = {"name": "limit", "in": "query", "schema": {"type": "string"}}
        base, cand = base_and_cand({"/a": {"get": get_op(params=[before])}}, {"/a": {"get": get_op(params=[after])}})
        self.assertTrue(find(diff_openapi(base, cand), "type_changed").breaking)


class TestResponseFieldOptional(unittest.TestCase):
    def test_response_field_became_optional_is_breaking(self):
        base_schema = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
        cand_schema = {"type": "object", "properties": {"id": {"type": "string"}}}
        base, cand = base_and_cand(
            {"/a": {"get": get_op(responses=json_response(base_schema))}},
            {"/a": {"get": get_op(responses=json_response(cand_schema))}},
        )
        change = find(diff_openapi(base, cand), "response_field_became_optional")
        self.assertTrue(change.breaking)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_added_required_is_breaking(self):
        before = {"type": "object", "properties": {"address": {"type": "object", "properties": {"city": {"type": "string"}}}}}
        after = {
            "type": "object",
            "properties": {
                "address": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                    "required": ["zip"],
                }
            },
        }
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body(before))}},
            {"/a": {"post": get_op(body=json_body(after))}},
        )
        change = find(diff_openapi(base, cand), "request_field_added_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, f"{JSON_BODY}:address.zip")

    def test_nested_array_item_enum_narrowed_is_breaking(self):
        before = {"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}}}}
        after = {"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string", "enum": ["a"]}}}}
        base, cand = base_and_cand(
            {"/a": {"post": get_op(body=json_body(before))}},
            {"/a": {"post": get_op(body=json_body(after))}},
        )
        change = find(diff_openapi(base, cand), "enum_narrowed")
        self.assertEqual(change.target, f"{JSON_BODY}:tags[]")

    def test_nested_response_property_removed_is_breaking(self):
        before = {"type": "object", "properties": {"user": {"type": "object", "properties": {"id": {"type": "string"}, "email": {"type": "string"}}}}}
        after = {"type": "object", "properties": {"user": {"type": "object", "properties": {"id": {"type": "string"}}}}}
        base, cand = base_and_cand(
            {"/a": {"get": get_op(responses=json_response(before))}},
            {"/a": {"get": get_op(responses=json_response(after))}},
        )
        change = find(diff_openapi(base, cand), "response_field_removed")
        self.assertEqual(change.target, f"{JSON_BODY}:user.email")

    def test_nested_schema_diff_through_refs(self):
        components = {"schemas": {"Addr": {"type": "object", "properties": {"zip": {"type": "string"}}}}}
        cand_components = {"schemas": {"Addr": {"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}}}
        body = {"content": {JSON_BODY: {"schema": {"type": "object", "properties": {"addr": {"$ref": "#/components/schemas/Addr"}}}}}}
        base = doc({"/a": {"post": get_op(body=body)}}, components)
        cand = doc({"/a": {"post": get_op(body=body)}}, cand_components)
        change = find(diff_openapi(base, cand), "request_field_became_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, f"{JSON_BODY}:addr.zip")

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"name": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}}}
        components = {"schemas": {"Node": node}}
        base = doc({"/a": {"get": get_op(responses=json_response({"$ref": "#/components/schemas/Node"}))}}, components)
        changed = copy.deepcopy(base)
        changed["components"]["schemas"]["Node"]["properties"]["name"]["type"] = "integer"
        report = diff_openapi(base, changed)
        self.assertEqual(kinds(report), ["type_changed"])


class TestParametersAndPaths(unittest.TestCase):
    def test_path_level_parameters_are_merged_into_operations(self):
        base = doc({"/a/{id}": {"parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}], "get": get_op()}})
        cand = doc(
            {
                "/a/{id}": {
                    "parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
                    "get": get_op(params=[{"name": "v", "in": "header", "required": True, "schema": {"type": "string"}}]),
                }
            }
        )
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), ["parameter_added_required"])

    def test_parameter_identity_includes_location(self):
        before = {"name": "token", "in": "query", "schema": {"type": "string"}}
        after = {"name": "token", "in": "header", "schema": {"type": "string"}}
        base, cand = base_and_cand({"/a": {"get": get_op(params=[before])}}, {"/a": {"get": get_op(params=[after])}})
        self.assertEqual(kinds(diff_openapi(base, cand)), ["parameter_added_optional", "parameter_removed"])

    def test_parameter_ref_is_resolved(self):
        components = {"parameters": {"Limit": {"name": "limit", "in": "query", "schema": {"type": "integer"}}}}
        base = doc({"/a": {"get": get_op(params=[{"$ref": "#/components/parameters/Limit"}])}}, components)
        cand_components = {"parameters": {"Limit": {"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}}}
        cand = doc({"/a": {"get": get_op(params=[{"$ref": "#/components/parameters/Limit"}])}}, cand_components)
        self.assertEqual(kinds(diff_openapi(base, cand)), ["parameter_became_required"])

    def test_unresolvable_ref_raises(self):
        base = doc({"/a": {"get": get_op(params=[{"$ref": "#/components/parameters/Missing"}])}})
        with self.assertRaises(ValueError):
            diff_openapi(base, base)


class TestReportContract(unittest.TestCase):
    def test_changes_are_sorted_and_independent_of_input_order(self):
        base = doc({"/z": {"get": get_op()}, "/a": {"get": get_op(), "delete": get_op()}})
        cand = doc({"/m": {"get": get_op()}, "/a": {"get": get_op()}})
        first = diff_openapi(base, cand)
        reordered_base = doc({"/a": {"delete": get_op(), "get": get_op()}, "/z": {"get": get_op()}})
        second = diff_openapi(reordered_base, cand)
        self.assertEqual(first.changes, second.changes)
        self.assertEqual(list(first.changes), sorted(first.changes, key=ChangeRecord.sort_key))
        self.assertEqual([c.path for c in first.changes], ["/a", "/m", "/z"])

    def test_breaking_changes_property_filters(self):
        base, cand = base_and_cand({"/a": {"get": get_op()}, "/b": {"get": get_op()}}, {"/a": {"get": get_op()}, "/c": {"get": get_op()}})
        report = diff_openapi(base, cand)
        self.assertEqual([c.kind for c in report.breaking_changes], ["path_removed"])
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertIs(report.has_breaking_changes, True)

    def test_json_text_inputs_are_accepted(self):
        base = json.dumps(doc({"/a": {"get": get_op()}}))
        cand = json.dumps(doc({}))
        self.assertTrue(diff_openapi(base, cand).has_breaking_changes)

    def test_non_mapping_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            diff_openapi([], doc({}))

    def test_invalid_json_raises_value_error(self):
        with self.assertRaises(ValueError):
            diff_openapi("{not json", doc({}))

    def test_every_kind_is_classified(self):
        self.assertEqual(set(CHANGE_KINDS), set(KIND_BREAKING))
        self.assertTrue(all(isinstance(v, bool) for v in KIND_BREAKING.values()))


if __name__ == "__main__":
    unittest.main()
