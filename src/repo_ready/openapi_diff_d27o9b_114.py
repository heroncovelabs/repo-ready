"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes the ``base`` and
``candidate`` documents (mappings, as returned by :func:`json.loads`) and
returns a :class:`DiffReport`: a sorted tuple of :class:`ChangeRecord` plus
the boolean gate :attr:`DiffReport.has_breaking_changes`.

The comparison covers paths, HTTP methods, parameters, request bodies,
response status codes, and the schemas of their media types (``type``,
``enum``, ``properties``, ``required``, ``items``), recursing into nested
objects and arrays.  Local ``$ref`` pointers such as
``#/components/schemas/User`` are resolved against each document's own root.
Other schema keywords (``allOf``, ``oneOf``, ``additionalProperties``...) are
not compared.

Breaking (``breaking=True``), for a client written against ``base``:

- ``path_removed``, ``operation_removed``, ``response_removed``,
  ``media_type_removed``;
- ``parameter_added_required``, ``parameter_required`` (optional became
  required);
- ``request_body_added`` when the new body is required, ``request_body_required``;
- ``field_required_added`` (a request field added as required),
  ``field_required`` (a request field became required);
- ``field_removed`` in a response, ``field_optional`` in a response (a
  response field stopped being guaranteed);
- ``type_changed``;
- ``enum_added`` (a value set where there was none), ``enum_narrowed``
  (values removed).  Narrowing is breaking for requests and responses alike.

Non-breaking: ``path_added``, ``operation_added``, ``response_added``,
``media_type_added``, ``parameter_added``, ``parameter_removed``,
``parameter_optional``, ``request_body_removed``, ``request_body_optional``,
``field_added`` (optional in a request, any field in a response),
``field_removed`` in a request, ``field_optional`` in a request,
``field_required`` in a response, ``enum_removed``, ``enum_widened``.

Changes are sorted by path, method, location, field, kind and detail, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "ChangeRecord",
    "DiffReport",
    "HTTP_METHODS",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"
_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level changes.
    ``location`` names the document part, for example ``parameters/query/limit``,
    ``requestBody/application/json`` or ``responses/200/application/json``.
    ``field`` is the dotted schema path inside that part (``user.address.zip``,
    ``tags[]``), or ``""``.
    """

    kind: str
    breaking: bool
    path: str
    method: str
    location: str
    field: str
    detail: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """All changes between two documents, sorted deterministically."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when at least one change is breaking."""
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def compare_openapi(base: object, candidate: object) -> DiffReport:
    """Compare ``candidate`` against ``base`` and classify every change.

    Raises :class:`TypeError` for non-mapping documents or malformed sections,
    and :class:`ValueError` for unresolvable or non-local ``$ref`` pointers.
    """
    return _Comparer(_document(base, "base"), _document(candidate, "candidate")).run()


def _document(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} OpenAPI document must be a mapping, not {type(value).__name__}")
    return value


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, not {type(value).__name__}")
    return value


def _sequence(value: object, label: str) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError(f"{label} must be a list, not {type(value).__name__}")
    return value


def _join(field: str, name: str) -> str:
    return f"{field}.{name}" if field else name


def _enum_key(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _sort_key(change: ChangeRecord) -> tuple:
    return (change.path, change.method, change.location, change.field, change.kind, change.detail)


class _Comparer:
    def __init__(self, base_root: Mapping, cand_root: Mapping) -> None:
        self.base_root = base_root
        self.cand_root = cand_root
        self.changes: list[ChangeRecord] = []

    def run(self) -> DiffReport:
        base_paths = _mapping(self.base_root.get("paths"), "base paths")
        cand_paths = _mapping(self.cand_root.get("paths"), "candidate paths")
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self._add(path, "", "path_removed", True, "paths", "", "path removed")
            elif path not in base_paths:
                self._add(path, "", "path_added", False, "paths", "", "path added")
            else:
                self._path_item(path, base_paths[path], cand_paths[path])
        return DiffReport(tuple(sorted(self.changes, key=_sort_key)))

    def _add(
        self,
        path: str,
        method: str,
        kind: str,
        breaking: bool,
        location: str,
        field: str,
        detail: str,
    ) -> None:
        self.changes.append(ChangeRecord(kind, breaking, path, method, location, field, detail))

    def _deref(self, root: Mapping, node: object, label: str) -> tuple[object, str | None]:
        """Follow local ``$ref`` pointers; return the target and the first ref used."""
        key = None
        hops = 0
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"{label}: unsupported $ref {ref!r}; only local '#/' refs")
            if key is None:
                key = ref
            target: object = root
            for part in ref[2:].split("/"):
                part = part.replace("~1", "/").replace("~0", "~")
                if not isinstance(target, Mapping) or part not in target:
                    raise ValueError(f"{label}: unresolved $ref {ref!r}")
                target = target[part]
            node = target
            hops += 1
            if hops > _MAX_REF_HOPS:
                raise ValueError(f"{label}: $ref chain longer than {_MAX_REF_HOPS} at {key!r}")
        return node, key

    def _resolve_map(self, root: Mapping, node: object, label: str) -> Mapping:
        resolved, _ = self._deref(root, node, label)
        return _mapping(resolved, label)

    def _path_item(self, path: str, base_item: object, cand_item: object) -> None:
        base_item = self._resolve_map(self.base_root, base_item, f"path {path}")
        cand_item = self._resolve_map(self.cand_root, cand_item, f"path {path}")
        base_ops = {m: base_item[m] for m in HTTP_METHODS if m in base_item}
        cand_ops = {m: cand_item[m] for m in HTTP_METHODS if m in cand_item}
        base_shared = base_item.get("parameters")
        cand_shared = cand_item.get("parameters")
        for method in HTTP_METHODS:
            if method in base_ops and method not in cand_ops:
                self._add(path, method, "operation_removed", True, "operations", "", "operation removed")
            elif method in cand_ops and method not in base_ops:
                self._add(path, method, "operation_added", False, "operations", "", "operation added")
            elif method in base_ops:
                self._operation(
                    path,
                    method,
                    base_ops[method],
                    cand_ops[method],
                    base_shared,
                    cand_shared,
                )

    def _operation(
        self,
        path: str,
        method: str,
        base_op: object,
        cand_op: object,
        base_shared: object,
        cand_shared: object,
    ) -> None:
        base_op = _mapping(base_op, f"{method} {path}")
        cand_op = _mapping(cand_op, f"{method} {path}")
        self._parameters(path, method, base_op, cand_op, base_shared, cand_shared)
        self._request_body(path, method, base_op.get("requestBody"), cand_op.get("requestBody"))
        self._responses(path, method, base_op.get("responses"), cand_op.get("responses"))

    def _parameters(
        self,
        path: str,
        method: str,
        base_op: Mapping,
        cand_op: Mapping,
        base_shared: object,
        cand_shared: object,
    ) -> None:
        base_params = self._param_map(base_shared, base_op.get("parameters"), self.base_root, path)
        cand_params = self._param_map(cand_shared, cand_op.get("parameters"), self.cand_root, path)
        for key in sorted(set(base_params) | set(cand_params)):
            location = f"parameters/{key[0]}/{key[1]}"
            if key not in cand_params:
                self._add(path, method, "parameter_removed", False, location, "", "parameter removed")
                continue
            cand_param = cand_params[key]
            if key not in base_params:
                if cand_param["required"]:
                    self._add(path, method, "parameter_added_required", True, location, "", "required parameter added")
                else:
                    self._add(path, method, "parameter_added", False, location, "", "optional parameter added")
                continue
            base_param = base_params[key]
            if not base_param["required"] and cand_param["required"]:
                self._add(path, method, "parameter_required", True, location, "", "parameter became required")
            elif base_param["required"] and not cand_param["required"]:
                self._add(path, method, "parameter_optional", False, location, "", "parameter became optional")
            self._schema(
                base_param["schema"],
                cand_param["schema"],
                _REQUEST,
                path,
                method,
                location,
                "",
                frozenset(),
            )

    def _param_map(self, shared: object, own: object, root: Mapping, path: str) -> dict[tuple, dict]:
        """Effective parameters keyed by ``(in, name)``; operation-level overrides path-level."""
        result: dict[tuple, dict] = {}
        for raw in (*_sequence(shared, f"{path} parameters"), *_sequence(own, f"{path} parameters")):
            label = f"{path} parameter"
            param = self._resolve_map(root, raw, label)
            location = param.get("in")
            name = param.get("name")
            if not isinstance(location, str) or not isinstance(name, str):
                raise TypeError(f"{label} needs string 'name' and 'in'")
            required = True if location == "path" else param.get("required") is True
            schema = param.get("schema", {})
            result[(location, name)] = {"required": required, "schema": schema}
        return result

    def _request_body(self, path: str, method: str, base_raw: object, cand_raw: object) -> None:
        if base_raw is None and cand_raw is None:
            return
        location = "requestBody"
        if base_raw is None:
            cand = self._resolve_map(self.cand_root, cand_raw, f"{path} requestBody")
            if cand.get("required") is True:
                self._add(path, method, "request_body_added", True, location, "", "required request body added")
            else:
                self._add(path, method, "request_body_added", False, location, "", "optional request body added")
            return
        base = self._resolve_map(self.base_root, base_raw, f"{path} requestBody")
        if cand_raw is None:
            self._add(path, method, "request_body_removed", False, location, "", "request body removed")
            return
        cand = self._resolve_map(self.cand_root, cand_raw, f"{path} requestBody")
        base_required = base.get("required") is True
        cand_required = cand.get("required") is True
        if not base_required and cand_required:
            self._add(path, method, "request_body_required", True, location, "", "request body became required")
        elif base_required and not cand_required:
            self._add(path, method, "request_body_optional", False, location, "", "request body became optional")
        self._content(
            path,
            method,
            location,
            _REQUEST,
            _mapping(base.get("content"), f"{path} requestBody content"),
            _mapping(cand.get("content"), f"{path} requestBody content"),
        )

    def _responses(self, path: str, method: str, base_raw: object, cand_raw: object) -> None:
        base = _mapping(base_raw, f"{method} {path} responses")
        cand = _mapping(cand_raw, f"{method} {path} responses")
        for code in sorted(set(base) | set(cand), key=str):
            location = f"responses/{code}"
            if code not in cand:
                self._add(path, method, "response_removed", True, location, "", "response status removed")
                continue
            if code not in base:
                self._add(path, method, "response_added", False, location, "", "response status added")
                continue
            base_resp = self._resolve_map(self.base_root, base[code], f"{path} response {code}")
            cand_resp = self._resolve_map(self.cand_root, cand[code], f"{path} response {code}")
            self._content(
                path,
                method,
                location,
                _RESPONSE,
                _mapping(base_resp.get("content"), f"{path} response {code} content"),
                _mapping(cand_resp.get("content"), f"{path} response {code} content"),
            )

    def _content(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        base_content: Mapping,
        cand_content: Mapping,
    ) -> None:
        for media in sorted(set(base_content) | set(cand_content)):
            media_location = f"{location}/{media}"
            if media not in cand_content:
                self._add(path, method, "media_type_removed", True, media_location, "", "media type removed")
                continue
            if media not in base_content:
                self._add(path, method, "media_type_added", False, media_location, "", "media type added")
                continue
            base_media = _mapping(base_content[media], f"{media_location}")
            cand_media = _mapping(cand_content[media], f"{media_location}")
            self._schema(
                base_media.get("schema", {}),
                cand_media.get("schema", {}),
                direction,
                path,
                method,
                media_location,
                "",
                frozenset(),
            )

    def _schema(
        self,
        base_raw: object,
        cand_raw: object,
        direction: str,
        path: str,
        method: str,
        location: str,
        field: str,
        seen: frozenset,
    ) -> None:
        base, base_key = self._deref(self.base_root, base_raw, f"{path} schema")
        cand, cand_key = self._deref(self.cand_root, cand_raw, f"{path} schema")
        if base_key is not None and cand_key is not None:
            pair = (base_key, cand_key)
            if pair in seen:
                return
            seen = seen | {pair}
        base = _mapping(base, f"{path} schema")
        cand = _mapping(cand, f"{path} schema")

        base_type = base.get("type")
        cand_type = cand.get("type")
        if base_type is not None and cand_type is not None and base_type != cand_type:
            self._add(
                path, method, "type_changed", True, location, field,
                f"type changed from {json.dumps(base_type)} to {json.dumps(cand_type)}",
            )
        self._enum(path, method, location, field, base, cand)

        base_props = _mapping(base.get("properties"), f"{path} schema properties")
        cand_props = _mapping(cand.get("properties"), f"{path} schema properties")
        base_req = set(_sequence(base.get("required"), f"{path} schema required"))
        cand_req = set(_sequence(cand.get("required"), f"{path} schema required"))
        for name in sorted(set(base_props) | set(cand_props)):
            sub_field = _join(field, name)
            if name not in cand_props:
                if direction == _REQUEST:
                    self._add(path, method, "field_removed", False, location, sub_field, "request field removed")
                else:
                    self._add(path, method, "field_removed", True, location, sub_field, "response field removed")
                continue
            if name not in base_props:
                if direction == _REQUEST and name in cand_req:
                    self._add(path, method, "field_required_added", True, location, sub_field, "required request field added")
                else:
                    self._add(path, method, "field_added", False, location, sub_field, "optional field added")
                continue
            base_required = name in base_req
            cand_required = name in cand_req
            if direction == _REQUEST:
                if not base_required and cand_required:
                    self._add(path, method, "field_required", True, location, sub_field, "request field became required")
                elif base_required and not cand_required:
                    self._add(path, method, "field_optional", False, location, sub_field, "request field became optional")
            else:
                if base_required and not cand_required:
                    self._add(path, method, "field_optional", True, location, sub_field, "response field no longer required")
                elif not base_required and cand_required:
                    self._add(path, method, "field_required", False, location, sub_field, "response field became required")
            self._schema(
                base_props[name], cand_props[name], direction, path, method, location, sub_field, seen
            )

        if "items" in base and "items" in cand:
            item_field = f"{field}[]" if field else "[]"
            self._schema(base["items"], cand["items"], direction, path, method, location, item_field, seen)

    def _enum(
        self,
        path: str,
        method: str,
        location: str,
        field: str,
        base: Mapping,
        cand: Mapping,
    ) -> None:
        base_enum = base.get("enum")
        cand_enum = cand.get("enum")
        if base_enum is None and cand_enum is None:
            return
        if base_enum is None:
            self._add(path, method, "enum_added", True, location, field, "enum added where none was declared")
            return
        if cand_enum is None:
            self._add(path, method, "enum_removed", False, location, field, "enum removed")
            return
        base_values = {_enum_key(v): v for v in _sequence(base_enum, f"{path} enum")}
        cand_values = {_enum_key(v): v for v in _sequence(cand_enum, f"{path} enum")}
        removed = sorted(set(base_values) - set(cand_values))
        added = sorted(set(cand_values) - set(base_values))
        if removed:
            self._add(
                path, method, "enum_narrowed", True, location, field,
                f"enum values removed: {', '.join(removed)}",
            )
        if added:
            self._add(
                path, method, "enum_widened", False, location, field,
                f"enum values added: {', '.join(added)}",
            )
