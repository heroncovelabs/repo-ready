"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

The comparator works on plain ``dict`` documents (already parsed JSON/YAML).
It inspects ``paths`` -> HTTP method -> ``parameters``, ``requestBody`` and
``responses``, following ``$ref`` pointers into ``components``.

Classification rules:

* removed path or operation                      -> breaking
* parameter newly added as required             -> breaking
* existing parameter becoming required          -> breaking
* request body newly required                   -> breaking
* request schema property newly required        -> breaking
* request schema property added as optional     -> non-breaking
* enum values removed (narrowed)                -> breaking
* enum values added                             -> non-breaking
* response status code removed                  -> breaking
* response status code added                    -> non-breaking
* response schema property removed              -> breaking
* response schema property added                -> non-breaking

Change records are returned sorted by ``(path, method, kind, location)`` so
output is deterministic.  ``has_breaking_changes`` is the gate verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

_MAX_REF_DEPTH = 32


@dataclass(frozen=True)
class ChangeRecord:
    """One detected difference between base and candidate specs."""

    severity: str
    kind: str
    path: str
    method: str
    location: str
    message: str


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the breaking-change gate verdict."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)


def compare_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> DiffReport:
    """Compare two OpenAPI dicts and return a :class:`DiffReport`.

    Raises ``TypeError`` when either document is not a mapping and
    ``ValueError`` when a document has no ``paths`` mapping.
    """
    _check_document(base, "base")
    _check_document(candidate, "candidate")

    checker = _Comparator(base, candidate)
    checker.run()
    changes = tuple(sorted(checker.changes, key=_sort_key))
    has_breaking = any(change.severity == BREAKING for change in changes)
    return DiffReport(changes=changes, has_breaking_changes=has_breaking)


def _check_document(doc: Any, label: str) -> None:
    if not isinstance(doc, Mapping):
        raise TypeError(f"{label} document must be a mapping")
    paths = doc.get("paths", {})
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label} document 'paths' must be a mapping")


def _sort_key(change: ChangeRecord) -> tuple[str, str, str, str, str]:
    return (change.path, change.method, change.kind, change.location, change.message)


class _Comparator:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def run(self) -> None:
        base_paths = self._paths(self.base)
        cand_paths = self._paths(self.candidate)
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self._add(BREAKING, "path-removed", path, "", "", f"path {path} removed")
                continue
            if path not in base_paths:
                self._add(NON_BREAKING, "path-added", path, "", "", f"path {path} added")
                continue
            self._compare_path(path, base_paths[path], cand_paths[path])

    # ----- helpers -------------------------------------------------------

    def _paths(self, doc: Mapping[str, Any]) -> Mapping[str, Any]:
        return doc.get("paths", {}) or {}

    def _resolve(self, doc: Mapping[str, Any], node: Any) -> Any:
        """Follow local ``$ref`` pointers (``#/components/...``)."""
        depth = 0
        while isinstance(node, Mapping) and "$ref" in node:
            depth += 1
            if depth > _MAX_REF_DEPTH:
                raise ValueError("$ref chain too deep or cyclic")
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"unsupported $ref: {ref!r}")
            target: Any = doc
            for part in ref[2:].split("/"):
                part = part.replace("~1", "/").replace("~0", "~")
                if not isinstance(target, Mapping) or part not in target:
                    raise ValueError(f"unresolvable $ref: {ref!r}")
                target = target[part]
            node = target
        return node

    def _add(
        self,
        severity: str,
        kind: str,
        path: str,
        method: str,
        location: str,
        message: str,
    ) -> None:
        self.changes.append(
            ChangeRecord(severity, kind, path, method, location, message)
        )

    def _compare_path(self, path: str, base_item: Any, cand_item: Any) -> None:
        base_item = self._resolve(self.base, base_item) or {}
        cand_item = self._resolve(self.candidate, cand_item) or {}
        base_ops = {m: base_item[m] for m in HTTP_METHODS if m in base_item}
        cand_ops = {m: cand_item[m] for m in HTTP_METHODS if m in cand_item}
        for method in sorted(set(base_ops) | set(cand_ops)):
            if method not in cand_ops:
                self._add(BREAKING, "operation-removed", path, method, "",
                          f"operation {method.upper()} {path} removed")
                continue
            if method not in base_ops:
                self._add(NON_BREAKING, "operation-added", path, method, "",
                          f"operation {method.upper()} {path} added")
                continue
            self._compare_operation(path, method, base_ops[method], cand_ops[method])


    def _compare_operation(self, path: str, method: str, base_op: Any, cand_op: Any) -> None:
        base_op = self._resolve(self.base, base_op) or {}
        cand_op = self._resolve(self.candidate, cand_op) or {}
        self._compare_parameters(path, method, base_op, cand_op)
        self._compare_request_body(path, method, base_op, cand_op)
        self._compare_responses(path, method, base_op, cand_op)

    def _parameter_map(self, doc: Mapping[str, Any], op: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        result: dict[str, Mapping[str, Any]] = {}
        params = op.get("parameters", []) or []
        for raw in params:
            param = self._resolve(doc, raw)
            if not isinstance(param, Mapping):
                continue
            name = param.get("name")
            location = param.get("in")
            if isinstance(name, str) and isinstance(location, str):
                result[f"{location}:{name}"] = param
        return result

    def _compare_parameters(self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]) -> None:
        base_params = self._parameter_map(self.base, base_op)
        cand_params = self._parameter_map(self.candidate, cand_op)
        for key in sorted(set(base_params) | set(cand_params)):
            loc = f"parameter {key}"
            if key not in cand_params:
                if base_params[key].get("required", False):
                    self._add(NON_BREAKING, "parameter-removed-required", path, method, loc,
                              f"required {loc} removed")
                else:
                    self._add(NON_BREAKING, "parameter-removed", path, method, loc,
                              f"optional {loc} removed")
                continue
            cand_req = bool(cand_params[key].get("required", False))
            if key not in base_params:
                if cand_req:
                    self._add(BREAKING, "parameter-added-required", path, method, loc,
                              f"new required {loc} added")
                else:
                    self._add(NON_BREAKING, "parameter-added-optional", path, method, loc,
                              f"new optional {loc} added")
                continue
            base_req = bool(base_params[key].get("required", False))
            if cand_req and not base_req:
                self._add(BREAKING, "parameter-became-required", path, method, loc,
                          f"{loc} became required")
            elif base_req and not cand_req:
                self._add(NON_BREAKING, "parameter-became-optional", path, method, loc,
                          f"{loc} became optional")

    def _request_schema(self, doc: Mapping[str, Any], op: Mapping[str, Any]) -> tuple[bool, Any]:
        body = self._resolve(doc, op.get("requestBody"))
        if not isinstance(body, Mapping):
            return False, None
        required = bool(body.get("required", False))
        content = body.get("content", {}) or {}
        media = content.get("application/json") if isinstance(content, Mapping) else None
        schema = media.get("schema") if isinstance(media, Mapping) else None
        return required, schema

    def _compare_request_body(self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]) -> None:
        base_req, base_schema = self._request_schema(self.base, base_op)
        cand_req, cand_schema = self._request_schema(self.candidate, cand_op)
        if base_schema is None and cand_schema is None and not (cand_req and not base_req):
            return
        if cand_req and not base_req:
            self._add(BREAKING, "request-body-required", path, method, "requestBody",
                      "request body became required")
        if base_schema is None and cand_schema is not None:
            self._add(NON_BREAKING, "request-body-added", path, method, "requestBody",
                      "request body added")
            return
        if base_schema is not None and cand_schema is None:
            self._add(BREAKING, "request-body-removed", path, method, "requestBody",
                      "request body removed")
            return
        self._compare_schema(
            path, method, "requestBody", base_schema, cand_schema, base_schema, cand_schema, "request"
        )

    def _compare_responses(self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]) -> None:
        base_resp = base_op.get("responses", {}) or {}
        cand_resp = cand_op.get("responses", {}) or {}
        for code in sorted(set(base_resp) | set(cand_resp), key=str):
            loc = f"response {code}"
            if code not in cand_resp:
                self._add(BREAKING, "response-removed", path, method, loc,
                          f"{loc} removed")
                continue
            if code not in base_resp:
                self._add(NON_BREAKING, "response-added", path, method, loc,
                          f"{loc} added")
                continue
            base_schema = self._response_schema(self.base, base_resp[code])
            cand_schema = self._response_schema(self.candidate, cand_resp[code])
            if base_schema is None or cand_schema is None:
                continue
            self._compare_schema(
                path, method, loc, base_schema, cand_schema, base_schema, cand_schema, "response"
            )

    def _response_schema(self, doc: Mapping[str, Any], response: Any) -> Any:
        response = self._resolve(doc, response)
        if not isinstance(response, Mapping):
            return None
        content = response.get("content", {}) or {}
        media = content.get("application/json") if isinstance(content, Mapping) else None
        return media.get("schema") if isinstance(media, Mapping) else None

    # ----- schema diff ---------------------------------------------------

    def _compare_schema(
        self,
        path: str,
        method: str,
        loc: str,
        base_schema: Any,
        cand_schema: Any,
        base_root: Any,
        cand_root: Any,
        side: str,
        _prefix: str = "",
        _depth: int = 0,
    ) -> None:
        """Diff two schemas. ``side`` is 'request' or 'response'.

        Request side: a property becoming required or newly added required is
        breaking; optional additions are not.  Response side: a removed
        property is breaking; additions are not.  Enum narrowing is breaking on
        both sides.  Nested object properties recurse with a dotted prefix.
        """
        if _depth > _MAX_REF_DEPTH:
            raise ValueError("schema nesting too deep")
        base_schema = self._resolve(self.base, base_schema)
        cand_schema = self._resolve(self.candidate, cand_schema)
        if not isinstance(base_schema, Mapping) or not isinstance(cand_schema, Mapping):
            return

        base_enum = base_schema.get("enum")
        cand_enum = cand_schema.get("enum")
        if isinstance(base_enum, list) and isinstance(cand_enum, list):
            removed = [v for v in base_enum if v not in cand_enum]
            added = [v for v in cand_enum if v not in base_enum]
            field = _prefix[:-1] if _prefix.endswith(".") else _prefix
            where = f"{loc} field {field}" if field else loc
            if removed:
                self._add(BREAKING, "enum-narrowed", path, method, where,
                          f"enum values removed from {where}: {removed!r}")
            if added:
                self._add(NON_BREAKING, "enum-widened", path, method, where,
                          f"enum values added to {where}: {added!r}")

        base_props = base_schema.get("properties", {}) or {}
        cand_props = cand_schema.get("properties", {}) or {}
        base_required = set(base_schema.get("required", []) or [])
        cand_required = set(cand_schema.get("required", []) or [])

        for name in sorted(set(base_props) | set(cand_props)):
            field = f"{_prefix}{name}"
            where = f"{loc} field {field}"
            if name not in cand_props:
                if side == "response":
                    self._add(BREAKING, "response-property-removed", path, method, where,
                              f"response property {field} removed")
                else:
                    self._add(NON_BREAKING, "request-property-removed", path, method, where,
                              f"request property {field} removed")
                continue
            if name not in base_props:
                if side == "request" and name in cand_required:
                    self._add(BREAKING, "request-field-added-required", path, method, where,
                              f"new required request field {field} added")
                elif side == "request":
                    self._add(NON_BREAKING, "request-field-added-optional", path, method, where,
                              f"new optional request field {field} added")
                else:
                    self._add(NON_BREAKING, "response-property-added", path, method, where,
                              f"response property {field} added")
                continue
            if side == "request" and name in cand_required and name not in base_required:
                self._add(BREAKING, "request-field-became-required", path, method, where,
                          f"request field {field} became required")
            elif side == "request" and name in base_required and name not in cand_required:
                self._add(NON_BREAKING, "request-field-became-optional", path, method, where,
                          f"request field {field} became optional")
            self._compare_schema(
                path, method, loc,
                base_props[name], cand_props[name],
                base_root, cand_root, side,
                _prefix=f"{field}.", _depth=_depth + 1,
            )

        base_items = base_schema.get("items")
        cand_items = cand_schema.get("items")
        if base_items is not None and cand_items is not None:
            self._compare_schema(
                path, method, loc, base_items, cand_items,
                base_root, cand_root, side,
                _prefix=f"{_prefix}[].", _depth=_depth + 1,
            )
