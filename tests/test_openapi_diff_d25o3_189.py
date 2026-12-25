import unittest

from repo_ready.openapi_diff_d25o3_189 import Change, OpenAPIDiffReport, diff_openapi


def doc(paths: dict) -> dict:
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}


def body_op(schema: dict, required: bool = True) -> dict:
    return {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        },
        "responses": {"200": {"description": "ok"}},
    }


def summary(report: OpenAPIDiffReport) -> list[tuple[str, bool]]:
    return [(c.kind, c.breaking) for c in report.changes]


class TestEndpoints(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        spec = doc({"/pets": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = diff_openapi(spec, spec)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_endpoint_is_breaking(self) -> None:
        base = doc({"/pets": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = doc({})
        report = diff_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(len(report.changes), 1)
        change = report.changes[0]
        self.assertEqual(change.kind, "endpoint.removed")
        self.assertEqual(change.path, "/pets")
        self.assertEqual(change.method, "get")
        self.assertTrue(change.breaking)

    def test_removed_method_only_is_breaking(self) -> None:
        base = doc({"/pets": {
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        }})
        cand = doc({"/pets": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("endpoint.removed", True)])
        self.assertEqual(report.changes[0].method, "delete")

    def test_added_endpoint_is_non_breaking(self) -> None:
        base = doc({})
        cand = doc({"/pets": {"post": {"responses": {"201": {"description": "made"}}}}})
        report = diff_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(summary(report), [("endpoint.added", False)])

    def test_removed_response_status_is_breaking(self) -> None:
        base = doc({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "none"}}}}})
        cand = doc({"/pets": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("response.removed", True)])
        self.assertEqual(report.changes[0].location, "responses.404")

    def test_added_response_status_is_non_breaking(self) -> None:
        base = doc({"/pets": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = doc({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "none"}}}}})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("response.added", False)])


class TestParameters(unittest.TestCase):
    def _op(self, params: list) -> dict:
        return {"get": {"parameters": params, "responses": {"200": {"description": "ok"}}}}

    def test_new_required_parameter_is_breaking(self) -> None:
        base = doc({"/pets": self._op([])})
        cand = doc({"/pets": self._op([
            {"name": "owner", "in": "query", "required": True, "schema": {"type": "string"}}
        ])})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("parameter.required_added", True)])
        self.assertEqual(report.changes[0].location, "parameters.query.owner")

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = doc({"/pets": self._op([])})
        cand = doc({"/pets": self._op([
            {"name": "limit", "in": "query", "schema": {"type": "integer"}}
        ])})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("parameter.added", False)])

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        base = doc({"/pets": self._op([{"name": "limit", "in": "query"}])})
        cand = doc({"/pets": self._op([{"name": "limit", "in": "query", "required": True}])})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("parameter.became_required", True)])

    def test_required_parameter_becoming_optional_is_non_breaking(self) -> None:
        base = doc({"/pets": self._op([{"name": "limit", "in": "query", "required": True}])})
        cand = doc({"/pets": self._op([{"name": "limit", "in": "query"}])})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("parameter.became_optional", False)])

    def test_removed_parameter_is_non_breaking(self) -> None:
        base = doc({"/pets": self._op([{"name": "limit", "in": "query"}])})
        cand = doc({"/pets": self._op([])})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("parameter.removed", False)])

    def test_same_name_in_different_location_is_a_different_parameter(self) -> None:
        base = doc({"/pets": self._op([{"name": "id", "in": "query"}])})
        cand = doc({"/pets": self._op([{"name": "id", "in": "header", "required": True}])})
        report = diff_openapi(base, cand)
        self.assertEqual(
            summary(report),
            [("parameter.required_added", True), ("parameter.removed", False)],
        )


class TestRequestSchema(unittest.TestCase):
    def test_new_required_field_is_breaking(self) -> None:
        base = doc({"/pets": {"post": body_op({
            "type": "object", "properties": {"name": {"type": "string"}}})}})
        cand = doc({"/pets": {"post": body_op({
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["age"]})}})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("request.field_required_added", True)])
        self.assertEqual(report.changes[0].location,
                         "requestBody.application/json.age")

    def test_new_optional_field_is_non_breaking(self) -> None:
        base = doc({"/pets": {"post": body_op({
            "type": "object", "properties": {"name": {"type": "string"}}})}})
        cand = doc({"/pets": {"post": body_op({
            "type": "object",
            "properties": {"name": {"type": "string"}, "tag": {"type": "string"}}})}})
        report = diff_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(summary(report), [("request.field_added", False)])

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        base = doc({"/pets": {"post": body_op({
            "type": "object", "properties": {"name": {"type": "string"}}})}})
        cand = doc({"/pets": {"post": body_op({
            "type": "object", "properties": {"name": {"type": "string"}},
            "required": ["name"]})}})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("request.field_became_required", True)])

    def test_request_body_becoming_required_is_breaking(self) -> None:
        schema = {"type": "object", "properties": {}}
        base = doc({"/pets": {"post": body_op(schema, required=False)}})
        cand = doc({"/pets": {"post": body_op(schema, required=True)}})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("request_body.became_required", True)])

    def test_request_body_becoming_optional_is_non_breaking(self) -> None:
        schema = {"type": "object", "properties": {}}
        base = doc({"/pets": {"post": body_op(schema, required=True)}})
        cand = doc({"/pets": {"post": body_op(schema, required=False)}})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("request_body.became_optional", False)])

    def test_removed_request_property_is_non_breaking(self) -> None:
        base = doc({"/pets": {"post": body_op({
            "type": "object", "properties": {
                "name": {"type": "string"}, "tag": {"type": "string"}}})}})
        cand = doc({"/pets": {"post": body_op({
            "type": "object", "properties": {"name": {"type": "string"}}})}})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("request.property_removed", False)])


class TestEnumsAndTypes(unittest.TestCase):
    def _body(self, schema: dict) -> dict:
        return doc({"/pets": {"post": body_op(schema)}})

    def test_removed_enum_value_is_breaking_narrowing(self) -> None:
        base = self._body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "green", "blue"]}}})
        cand = self._body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "green"]}}})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("schema.enum_narrowed", True)])
        self.assertIn("'blue'", report.changes[0].detail)
        self.assertEqual(report.changes[0].location,
                         "requestBody.application/json.color")

    def test_added_enum_value_is_non_breaking_widening(self) -> None:
        base = self._body({"type": "string", "enum": ["red"]})
        cand = self._body({"type": "string", "enum": ["red", "pink"]})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("schema.enum_widened", False)])

    def test_enum_introduced_is_breaking(self) -> None:
        base = self._body({"type": "string"})
        cand = self._body({"type": "string", "enum": ["red"]})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("schema.enum_narrowed", True)])

    def test_same_enum_is_not_a_change(self) -> None:
        schema = {"type": "string", "enum": ["a", "b"]}
        report = diff_openapi(self._body(schema), self._body(dict(schema)))
        self.assertEqual(report.changes, ())

    def test_type_change_is_breaking(self) -> None:
        base = self._body({"type": "integer"})
        cand = self._body({"type": "string"})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("schema.type_changed", True)])


class TestResponses(unittest.TestCase):
    def _resp(self, schema: dict) -> dict:
        return doc({"/pets": {"get": {"responses": {"200": {
            "description": "ok",
            "content": {"application/json": {"schema": schema}},
        }}}}})

    def test_removed_response_property_is_breaking(self) -> None:
        base = self._resp({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"}}})
        cand = self._resp({"type": "object", "properties": {"id": {"type": "integer"}}})
        report = diff_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(summary(report), [("response.property_removed", True)])
        self.assertEqual(report.changes[0].location,
                         "responses.200.application/json.name")

    def test_added_response_property_is_non_breaking(self) -> None:
        base = self._resp({"type": "object", "properties": {"id": {"type": "integer"}}})
        cand = self._resp({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"}}})
        report = diff_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(summary(report), [("response.property_added", False)])

    def test_response_media_type_removed_is_breaking(self) -> None:
        base = doc({"/pets": {"get": {"responses": {"200": {
            "description": "ok",
            "content": {
                "application/json": {"schema": {"type": "object"}},
                "text/csv": {"schema": {"type": "string"}},
            }}}}}})
        cand = self._resp({"type": "object"})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("response.media_removed", True)])


class TestNestedSchemas(unittest.TestCase):
    def _body(self, schema: dict) -> dict:
        return doc({"/orders": {"post": body_op(schema)}})

    def test_nested_object_new_required_field_is_breaking(self) -> None:
        base = self._body({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"city": {"type": "string"}}}}})
        cand = self._body({"type": "object", "properties": {"address": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
            "required": ["zip"]}}})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("request.field_required_added", True)])
        self.assertEqual(
            report.changes[0].location,
            "requestBody.application/json.address.zip",
        )

    def test_nested_enum_narrowing_is_breaking(self) -> None:
        base = self._body({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"state": {
                "type": "string", "enum": ["CA", "NY"]}}}}})
        cand = self._body({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"state": {
                "type": "string", "enum": ["CA"]}}}}})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("schema.enum_narrowed", True)])
        self.assertEqual(
            report.changes[0].location,
            "requestBody.application/json.address.state",
        )

    def test_array_items_are_compared_recursively(self) -> None:
        base = self._body({"type": "object", "properties": {"lines": {
            "type": "array", "items": {"type": "object", "properties": {
                "sku": {"type": "string"}}}}}})
        cand = self._body({"type": "object", "properties": {"lines": {
            "type": "array", "items": {"type": "object", "properties": {
                "sku": {"type": "string"}, "qty": {"type": "integer"}},
                "required": ["qty"]}}}})
        report = diff_openapi(base, cand)
        self.assertEqual(summary(report), [("request.field_required_added", True)])
        self.assertEqual(
            report.changes[0].location,
            "requestBody.application/json.lines[].qty",
        )


class TestReportOrderingAndVerdict(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        base = doc({
            "/b": {"get": {"responses": {"200": {"description": "ok"}}}},
            "/a": {"get": {"responses": {"200": {"description": "ok"}}}},
        })
        cand = doc({"/c": {"get": {"responses": {"200": {"description": "ok"}}}}})
        first = diff_openapi(base, cand)
        second = diff_openapi(base, cand)
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], ["/a", "/b", "/c"])
        self.assertIsInstance(first.changes, tuple)
        self.assertIsInstance(first.changes[0], Change)

    def test_breaking_and_non_breaking_partition(self) -> None:
        base = doc({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "none"}}}}})
        cand = doc({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "500": {"description": "err"}}}}})
        report = diff_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual([c.kind for c in report.breaking_changes], ["response.removed"])
        self.assertEqual([c.kind for c in report.non_breaking_changes], ["response.added"])

    def test_non_breaking_only_gate_is_false(self) -> None:
        base = doc({})
        cand = doc({"/x": {"get": {"responses": {"200": {"description": "ok"}}}}})
        self.assertFalse(diff_openapi(base, cand).has_breaking_changes)


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_document_raises(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(None, doc({}))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_openapi(doc({}), []  # type: ignore[arg-type]
                         )

    def test_paths_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi({"paths": []}, doc({}))  # type: ignore[dict-item]

    def test_parameter_without_name_raises(self) -> None:
        base = doc({"/p": {"get": {"parameters": [{"in": "query"}],
                                   "responses": {"200": {"description": "ok"}}}}})
        with self.assertRaises(TypeError):
            diff_openapi(base, base)

    def test_required_must_list_strings(self) -> None:
        base = doc({"/p": {"post": body_op({"type": "object", "required": [1],
                                            "properties": {}})}})
        with self.assertRaises(TypeError):
            diff_openapi(base, base)


if __name__ == "__main__":
    unittest.main()
