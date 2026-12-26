import copy
import json
import unittest

from repo_ready.openapi_diff_d26o7b_038 import ApiDiffResult, ChangeRecord, compare_openapi


def _doc(paths: dict) -> dict:
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}


def _op(
    *,
    parameters: list | None = None,
    body: dict | None = None,
    responses: dict | None = None,
) -> dict:
    operation: dict = {
        "responses": responses if responses is not None else {"200": {"description": "ok"}}
    }
    if parameters is not None:
        operation["parameters"] = parameters
    if body is not None:
        operation["requestBody"] = body
    return operation


def _json_body(schema: dict, required: bool | None = None) -> dict:
    body: dict = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _json_response(schema: dict) -> dict:
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(result: ApiDiffResult) -> list[tuple[str, bool]]:
    return [(change.kind, change.breaking) for change in result.changes]


class _Base(unittest.TestCase):
    def assertOnly(self, result: ApiDiffResult, kind: str, breaking: bool) -> None:
        self.assertEqual(_kinds(result), [(kind, breaking)], result.changes)
        self.assertEqual(result.has_breaking_changes, breaking)


class TestBreakingRemovals(_Base):
    def test_removed_path_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        candidate = _doc({"/a": {"get": _op()}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "path_removed", True)
        self.assertEqual(result.changes[0].path, "/b")

    def test_removed_operation_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(), "delete": _op()}})
        candidate = _doc({"/a": {"get": _op()}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "operation_removed", True)
        self.assertEqual(result.changes[0].method, "delete")

    def test_removed_response_status_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(responses={"200": {"description": "ok"},
                                                   "404": {"description": "no"}})}})
        candidate = _doc({"/a": {"get": _op(responses={"200": {"description": "ok"}})}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "response_removed", True)
        self.assertEqual(result.changes[0].name, "404")

    def test_removed_response_property_is_breaking(self) -> None:
        schema = {"type": "object", "properties": {"id": {"type": "string"},
                                                   "name": {"type": "string"}}}
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(schema)})}})
        trimmed = {"type": "object", "properties": {"id": {"type": "string"}}}
        candidate = _doc({"/a": {"get": _op(responses={"200": _json_response(trimmed)})}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "field_removed", True)
        self.assertEqual(result.changes[0].field, "name")

    def test_removed_response_media_type_is_breaking(self) -> None:
        both = {"description": "ok", "content": {
            "application/json": {"schema": {"type": "string"}},
            "text/plain": {"schema": {"type": "string"}}}}
        only_json = {"description": "ok", "content": {
            "application/json": {"schema": {"type": "string"}}}}
        base = _doc({"/a": {"get": _op(responses={"200": both})}})
        candidate = _doc({"/a": {"get": _op(responses={"200": only_json})}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "media_type_removed", True)
        self.assertEqual(result.changes[0].name, "200 text/plain")

    def test_removed_request_media_type_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body={"content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}}}})}})
        candidate = _doc({"/a": {"post": _op(body={"content": {
            "application/json": {"schema": {"type": "object"}}}})}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "media_type_removed", True)
        self.assertEqual(result.changes[0].name, "application/xml")

    def test_removed_response_enum_value_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "string", "enum": ["a", "b"]})})}})
        candidate = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "string", "enum": ["a"]})})}})
        self.assertOnly(compare_openapi(base, candidate), "enum_narrowed", True)


class TestNewlyRequired(_Base):
    def test_new_required_parameter_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
        candidate = _doc({"/a": {"get": _op(parameters=[
            {"name": "q", "in": "query"},
            {"name": "tenant", "in": "query", "required": True}])}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "parameter_added_required", True)
        self.assertEqual(result.changes[0].name, "tenant")

    def test_optional_parameter_became_required_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
        candidate = _doc({"/a": {"get": _op(parameters=[
            {"name": "q", "in": "query", "required": True}])}})
        self.assertOnly(compare_openapi(base, candidate), "parameter_became_required", True)

    def test_request_body_added_required_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _op()}})
        candidate = _doc({"/a": {"post": _op(body=_json_body({"type": "object"}, True))}})
        self.assertOnly(compare_openapi(base, candidate), "request_body_added_required", True)

    def test_request_body_became_required_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body({"type": "object"}, False))}})
        candidate = _doc({"/a": {"post": _op(body=_json_body({"type": "object"}, True))}})
        self.assertOnly(compare_openapi(base, candidate), "request_body_became_required", True)

    def test_new_required_request_field_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"name": {"type": "string"}}}))}})
        candidate = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"name": {"type": "string"},
                                              "email": {"type": "string"}},
             "required": ["email"]}))}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "field_added_required", True)
        self.assertEqual(result.changes[0].field, "email")

    def test_existing_request_field_became_required_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"name": {"type": "string"}}}))}})
        candidate = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"name": {"type": "string"}},
             "required": ["name"]}))}})
        self.assertOnly(compare_openapi(base, candidate), "field_became_required", True)


class TestAdditiveNonBreaking(_Base):
    def test_added_path_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _op()}})
        candidate = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        self.assertOnly(compare_openapi(base, candidate), "path_added", False)

    def test_added_operation_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _op()}})
        candidate = _doc({"/a": {"get": _op(), "put": _op()}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "operation_added", False)
        self.assertEqual(result.changes[0].method, "put")

    def test_added_response_status_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _op()}})
        candidate = _doc({"/a": {"get": _op(responses={
            "200": {"description": "ok"}, "202": {"description": "queued"}})}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "response_added", False)
        self.assertEqual(result.changes[0].name, "202")

    def test_added_response_property_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"id": {"type": "string"}}})})}})
        candidate = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"id": {"type": "string"},
                                              "createdAt": {"type": "string"}}})})}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "field_added", False)
        self.assertEqual(result.changes[0].field, "createdAt")

    def test_added_optional_request_field_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"name": {"type": "string"}}}))}})
        candidate = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"name": {"type": "string"},
                                              "nickname": {"type": "string"}}}))}})
        self.assertOnly(compare_openapi(base, candidate), "field_added", False)

    def test_added_optional_parameter_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _op()}})
        candidate = _doc({"/a": {"get": _op(parameters=[
            {"name": "limit", "in": "query", "schema": {"type": "integer"}}])}})
        self.assertOnly(compare_openapi(base, candidate), "parameter_added", False)

    def test_added_optional_request_body_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": _op()}})
        candidate = _doc({"/a": {"post": _op(body=_json_body({"type": "object"}, False))}})
        self.assertOnly(compare_openapi(base, candidate), "request_body_added", False)

    def test_parameter_became_optional_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(parameters=[
            {"name": "q", "in": "query", "required": True}])}})
        candidate = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
        self.assertOnly(compare_openapi(base, candidate), "parameter_became_optional", False)

    def test_request_body_became_optional_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body({"type": "object"}, True))}})
        candidate = _doc({"/a": {"post": _op(body=_json_body({"type": "object"}, False))}})
        self.assertOnly(compare_openapi(base, candidate), "request_body_became_optional", False)

    def test_request_field_became_optional_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"name": {"type": "string"}},
             "required": ["name"]}))}})
        candidate = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"name": {"type": "string"}}}))}})
        self.assertOnly(compare_openapi(base, candidate), "field_became_optional", False)

    def test_removed_parameter_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
        candidate = _doc({"/a": {"get": _op()}})
        self.assertOnly(compare_openapi(base, candidate), "parameter_removed", False)

    def test_removed_request_field_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"name": {"type": "string"},
                                              "legacy": {"type": "string"}}}))}})
        candidate = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"name": {"type": "string"}}}))}})
        self.assertOnly(compare_openapi(base, candidate), "field_removed", False)

    def test_removed_request_body_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body({"type": "object"}))}})
        candidate = _doc({"/a": {"post": _op()}})
        self.assertOnly(compare_openapi(base, candidate), "request_body_removed", False)


class TestEnumsAndTypes(_Base):
    def test_request_enum_gained_value_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(parameters=[{
            "name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}])}})
        candidate = _doc({"/a": {"get": _op(parameters=[{
            "name": "sort", "in": "query",
            "schema": {"type": "string", "enum": ["asc", "desc"]}}])}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "enum_widened", False)
        self.assertEqual(result.changes[0].name, "sort")

    def test_request_enum_removed_altogether_is_non_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"color": {"type": "string",
                                                       "enum": ["red", "blue"]}}}))}})
        candidate = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"color": {"type": "string"}}}))}})
        self.assertOnly(compare_openapi(base, candidate), "enum_widened", False)

    def test_request_enum_added_where_none_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"color": {"type": "string"}}}))}})
        candidate = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"color": {"type": "string",
                                                       "enum": ["red"]}}}))}})
        self.assertOnly(compare_openapi(base, candidate), "enum_narrowed", True)

    def test_request_enum_value_removed_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"color": {"type": "string",
                                                       "enum": ["red", "blue"]}}}))}})
        candidate = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"color": {"type": "string",
                                                       "enum": ["red"]}}}))}})
        self.assertOnly(compare_openapi(base, candidate), "enum_narrowed", True)

    def test_parameter_enum_added_where_none_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(parameters=[{
            "name": "sort", "in": "query", "schema": {"type": "string"}}])}})
        candidate = _doc({"/a": {"get": _op(parameters=[{
            "name": "sort", "in": "query",
            "schema": {"type": "string", "enum": ["asc"]}}])}})
        self.assertOnly(compare_openapi(base, candidate), "enum_narrowed", True)

    def test_response_enum_added_where_none_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "string"})})}})
        candidate = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "string", "enum": ["ok"]})})}})
        self.assertOnly(compare_openapi(base, candidate), "enum_narrowed", True)

    def test_request_type_change_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"age": {"type": "integer"}}}))}})
        candidate = _doc({"/a": {"post": _op(body=_json_body(
            {"type": "object", "properties": {"age": {"type": "string"}}}))}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "type_changed", True)
        self.assertEqual(result.changes[0].field, "age")

    def test_response_type_change_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "integer"})})}})
        candidate = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "string"})})}})
        self.assertOnly(compare_openapi(base, candidate), "type_changed", True)

    def test_parameter_type_change_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(parameters=[{
            "name": "n", "in": "query", "schema": {"type": "integer"}}])}})
        candidate = _doc({"/a": {"get": _op(parameters=[{
            "name": "n", "in": "query", "schema": {"type": "string"}}])}})
        self.assertOnly(compare_openapi(base, candidate), "type_changed", True)


class TestNestedSchemas(_Base):
    def test_nested_object_field_newly_required_is_breaking(self) -> None:
        def body(required: list) -> dict:
            address = {"type": "object", "properties": {"zip": {"type": "string"}},
                       "required": required}
            return _json_body({"type": "object", "properties": {"address": address}})

        base = _doc({"/a": {"post": _op(body=body([]))}})
        candidate = _doc({"/a": {"post": _op(body=body(["zip"]))}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "field_became_required", True)
        self.assertEqual(result.changes[0].field, "address.zip")

    def test_array_items_enum_narrowed_is_breaking(self) -> None:
        def body(values: list) -> dict:
            items = {"type": "string", "enum": values}
            return _json_body({"type": "object", "properties": {
                "tags": {"type": "array", "items": items}}})

        base = _doc({"/a": {"post": _op(body=body(["x", "y"]))}})
        candidate = _doc({"/a": {"post": _op(body=body(["x"]))}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "enum_narrowed", True)
        self.assertEqual(result.changes[0].field, "tags[]")

    def test_nested_response_property_removed_is_breaking(self) -> None:
        def response(inner: dict) -> dict:
            return _json_response({"type": "object", "properties": {
                "user": {"type": "object", "properties": inner}}})

        base = _doc({"/a": {"get": _op(responses={"200": response(
            {"id": {"type": "string"}, "email": {"type": "string"}})})}})
        candidate = _doc({"/a": {"get": _op(responses={"200": response(
            {"id": {"type": "string"}})})}})
        result = compare_openapi(base, candidate)
        self.assertOnly(result, "field_removed", True)
        self.assertEqual(result.changes[0].field, "user.email")

    def test_refs_are_resolved_in_components(self) -> None:
        def document(zip_type: str) -> dict:
            doc = _doc({"/a": {"post": _op(body={"content": {"application/json": {
                "schema": {"$ref": "#/components/schemas/Address"}}}})}})
            doc["components"] = {"schemas": {"Address": {"type": "object", "properties": {
                "zip": {"type": zip_type}}}}}
            return doc

        result = compare_openapi(document("string"), document("integer"))
        self.assertOnly(result, "type_changed", True)
        self.assertEqual(result.changes[0].field, "zip")

    def test_recursive_schema_terminates(self) -> None:
        def document(extra: bool) -> dict:
            node_props = {"label": {"type": "string"}, "children": {
                "type": "array", "items": {"$ref": "#/components/schemas/Node"}}}
            if extra:
                node_props["depth"] = {"type": "integer"}
            doc = _doc({"/a": {"get": _op(responses={"200": _json_response(
                {"$ref": "#/components/schemas/Node"})})}})
            doc["components"] = {"schemas": {"Node": {"type": "object",
                                                      "properties": node_props}}}
            return doc

        result = compare_openapi(document(False), document(True))
        self.assertOnly(result, "field_added", False)
        self.assertEqual(result.changes[0].field, "depth")

    def test_unresolved_ref_raises(self) -> None:
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"$ref": "#/components/schemas/Missing"})})}})
        with self.assertRaises(ValueError):
            compare_openapi(base, _doc({"/a": {"get": _op(responses={"200": _json_response(
                {"type": "object"})})}}))


class TestGateAndDeterminism(_Base):
    def test_identical_documents_have_no_changes(self) -> None:
        doc = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
        result = compare_openapi(doc, copy.deepcopy(doc))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_non_breaking_only_changes_do_not_gate(self) -> None:
        base = _doc({"/a": {"get": _op()}})
        candidate = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        self.assertFalse(compare_openapi(base, candidate).has_breaking_changes)

    def test_changes_are_sorted_and_independent_of_input_order(self) -> None:
        base = _doc({"/z": {"get": _op()}, "/a": {"get": _op(), "delete": _op()}})
        candidate = _doc({"/m": {"get": _op()}})
        result = compare_openapi(base, candidate)
        paths = [change.path for change in result.changes]
        self.assertEqual(paths, sorted(paths))
        reordered_base = _doc({"/a": {"delete": _op(), "get": _op()}, "/z": {"get": _op()}})
        self.assertEqual(compare_openapi(reordered_base, candidate), result)

    def test_json_text_input_is_accepted(self) -> None:
        base = _doc({"/a": {"get": _op()}})
        candidate = _doc({})
        result = compare_openapi(json.dumps(base), json.dumps(candidate))
        self.assertOnly(result, "path_removed", True)

    def test_to_dict_has_every_field(self) -> None:
        base = _doc({"/a": {"get": _op()}})
        result = compare_openapi(base, _doc({}))
        record = result.changes[0]
        self.assertIsInstance(record, ChangeRecord)
        self.assertEqual(set(record.to_dict()), {
            "kind", "breaking", "path", "method", "location", "name", "field", "message"})

    def test_non_object_document_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], _doc({}))


if __name__ == "__main__":
    unittest.main()
