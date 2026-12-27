"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes the ``base`` and
``candidate`` documents (mappings, as returned by :func:`json.loads`) and
returns an :class:`OpenApiDiff` holding deterministic, sorted
:class:`ApiChange` records plus the boolean gate verdict
:attr:`OpenApiDiff.has_breaking_changes`.

Compared subset
    * paths and HTTP methods of each path item;
    * effective parameters of each operation (path-level parameters overridden
      by operation-level ones, keyed by ``(in, name)``): presence, ``required``
      and the schema's ``type`` and ``enum``;
    * request bodies: presence, ``required``, media types and schemas;
    * responses: status codes, media types and schemas;
    * schemas: ``type``, ``enum``, ``properties``, ``required`` and ``items``,
      recursively.  Local ``$ref`` pointers (``#/...``) are resolved.

Direction
    Schemas under a request (parameters, request bodies) are compared as
    inputs a client sends; schemas under a response are compared as outputs a
    client reads.  The direction decides which field changes are breaking.

Breaking (``breaking=True``)
    * removed path, HTTP method, response status code or media type;
    * parameter added as required, or changed from optional to required;
    * request body added as required, or changed from optional to required;
    * request field added as required, or changed from optional to required;
    * response field removed, or changed from required to optional;
    * ``type`` changed on a parameter or schema present in both documents;
    * enum narrowed: a value removed, or an ``enum`` added where none was.
      This applies to requests and responses alike.

Non-breaking
    * added path, method, response status code or media type;
    * parameter removed, or changed from required to optional;
    * request body removed, or changed from required to optional;
    * optional request field added; response field added (even if required);
    * request field removed; request field changed from required to optional;
    * response field changed from optional to required;
    * enum widened: a value added, or the ``enum`` removed altogether.

Not compared: ``allOf``/``oneOf``/``anyOf``, ``additionalProperties``, headers,
callbacks, security and any schema keyword outside the list above.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

#: Keys of a path item that describe operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Every kind of change this module reports.
CHANGE_KINDS = (
    "path_added",
    "path_removed",
    "method_added",
    "method_removed",
    "parameter_added",
    "parameter_removed",
    "parameter_required",
    "parameter_optional",
    "request_body_added",
    "request_body_removed",
    "request_body_required",
    "request_body_optional",
    "status_added",
    "status_removed",
    "media_type_added",
    "media_type_removed",
    "field_added",
    "field_removed",
    "field_required",
    "field_optional",
    "type_changed",
    "enum_narrowed",
    "enum_widened",
)


@dataclass(frozen=True)
class ApiChange:
    """One change between the base and candidate documents.

    ``method`` is ``None`` for path-level changes.  ``where`` names the place
    inside the operation (``"parameter query limit"``, ``"request body"``,
    ``"response 200 application/json field address.zip"`` and so on), or is
    ``""`` for path and method changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    where: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "breaking": self.breaking,
            "path": self.path,
            "method": self.method,
            "where": self.where,
            "message": self.message,
        }


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted change records and the gate verdict for one comparison."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


class _Comparison:
    """Accumulates changes for one pair of documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.docs = {"base": base, "candidate": candidate}
        self.changes: list[ApiChange] = []
        # Pairs of schema objects currently being compared; stops recursion
        # through self-referencing $ref schemas.
        self._active: set[tuple[int, int]] = set()

    def add(
        self,
        kind: str,
        breaking: bool,
        path: str,
        method: str | None,
        where: str,
        message: str,
    ) -> None:
        self.changes.append(ApiChange(kind, breaking, path, method, where, message))

    # -- reference resolution -------------------------------------------------

    def deref(self, side: str, node: object) -> object:
        """Follow local ``$ref`` pointers in document ``side`` from ``node``."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"{side}: only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"{side}: circular $ref {ref!r}")
            seen.add(ref)
            target: object = self.docs[side]
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(target, Mapping) or token not in target:
                    raise ValueError(f"{side}: unresolved $ref {ref!r}")
                target = target[token]
            node = target
        return node

    # -- document walk ----------------------------------------------------------

    def compare_paths(self) -> None:
        base_paths = _mapping(self.docs["base"], "paths", "base")
        cand_paths = _mapping(self.docs["candidate"], "paths", "candidate")
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self.add("path_removed", True, path, None, "", "path removed")
                continue
            if path not in base_paths:
                self.add("path_added", False, path, None, "", "path added")
                continue
            base_item = self.deref("base", base_paths[path])
            cand_item = self.deref("candidate", cand_paths[path])
            _require_mapping(base_item, f"base path {path!r}")
            _require_mapping(cand_item, f"candidate path {path!r}")
            self.compare_path_item(path, base_item, cand_item)

    def compare_path_item(self, path: str, base_item: Mapping, cand_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_base = method in base_item
            in_cand = method in cand_item
            if in_base and not in_cand:
                self.add("method_removed", True, path, method, "", f"{method.upper()} removed")
            elif in_cand and not in_base:
                self.add("method_added", False, path, method, "", f"{method.upper()} added")
            elif in_base and in_cand:
                base_op = self.deref("base", base_item[method])
                cand_op = self.deref("candidate", cand_item[method])
                _require_mapping(base_op, f"base {method.upper()} {path}")
                _require_mapping(cand_op, f"candidate {method.upper()} {path}")
                self.compare_operation(path, method, base_item, base_op, cand_item, cand_op)

    def compare_operation(
        self,
        path: str,
        method: str,
        base_item: Mapping,
        base_op: Mapping,
        cand_item: Mapping,
        cand_op: Mapping,
    ) -> None:
        base_params = self.effective_parameters("base", base_item, base_op, path, method)
        cand_params = self.effective_parameters("candidate", cand_item, cand_op, path, method)
        self.compare_parameters(path, method, base_params, cand_params)
        self.compare_request_body(path, method, base_op, cand_op)
        self.compare_responses(path, method, base_op, cand_op)

    def effective_parameters(
        self, side: str, item: Mapping, op: Mapping, path: str, method: str
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to the resolved parameter, operation overriding path."""
        result: dict[tuple[str, str], Mapping] = {}
        for owner in (item, op):
            declared = owner.get("parameters")
            if declared is None:
                continue
            if not isinstance(declared, list):
                raise ValueError(f"{side} {method.upper()} {path}: 'parameters' must be an array")
            for entry in declared:
                parameter = self.deref(side, entry)
                _require_mapping(parameter, f"{side} {method.upper()} {path} parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(
                        f"{side} {method.upper()} {path}: parameter needs string 'name' and 'in'"
                    )
                result[(location, name)] = parameter
        return result

    def compare_parameters(
        self,
        path: str,
        method: str,
        base_params: Mapping[tuple[str, str], Mapping],
        cand_params: Mapping[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(base_params) | set(cand_params)):
            location, name = key
            where = f"parameter {location} {name}"
            if key not in cand_params:
                self.add("parameter_removed", False, path, method, where, f"{where} removed")
                continue
            cand = cand_params[key]
            if key not in base_params:
                required = _is_required(cand, location)
                self.add(
                    "parameter_added",
                    required,
                    path,
                    method,
                    where,
                    f"{where} added" + (" as required" if required else " as optional"),
                )
                continue
            base = base_params[key]
            was, now = _is_required(base, location), _is_required(cand, location)
            if not was and now:
                self.add("parameter_required", True, path, method, where, f"{where} became required")
            elif was and not now:
                self.add("parameter_optional", False, path, method, where, f"{where} became optional")
            self._compare_schema_pair(
                path, method, where, base.get("schema"), cand.get("schema"), "request"
            )

    def compare_request_body(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        base_body = self._body(base_op, "base", path, method)
        cand_body = self._body(cand_op, "candidate", path, method)
        where = "request body"
        if base_body is None and cand_body is None:
            return
        if base_body is None:
            required = _body_required(cand_body)
            self.add(
                "request_body_added",
                required,
                path,
                method,
                where,
                "request body added" + (" as required" if required else " as optional"),
            )
            self._compare_content(path, method, where, {}, _content(cand_body), "request")
            return
        if cand_body is None:
            self.add("request_body_removed", False, path, method, where, "request body removed")
            self._compare_content(path, method, where, _content(base_body), {}, "request")
            return
        was, now = _body_required(base_body), _body_required(cand_body)
        if not was and now:
            self.add("request_body_required", True, path, method, where, "request body became required")
        elif was and not now:
            self.add("request_body_optional", False, path, method, where, "request body became optional")
        self._compare_content(
            path, method, where, _content(base_body), _content(cand_body), "request"
        )

    def _body(self, op: Mapping, side: str, path: str, method: str) -> Mapping | None:
        body = op.get("requestBody")
        if body is None:
            return None
        body = self.deref(side, body)
        _require_mapping(body, f"{side} {method.upper()} {path} requestBody")
        return body

    def compare_responses(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        base_responses = _mapping(base_op, "responses", f"base {method.upper()} {path}")
        cand_responses = _mapping(cand_op, "responses", f"candidate {method.upper()} {path}")
        for status in sorted(set(base_responses) | set(cand_responses), key=str):
            where = f"response {status}"
            if status not in cand_responses:
                self.add("status_removed", True, path, method, where, f"{where} removed")
                continue
            if status not in base_responses:
                self.add("status_added", False, path, method, where, f"{where} added")
                continue
            base_resp = self.deref("base", base_responses[status])
            cand_resp = self.deref("candidate", cand_responses[status])
            _require_mapping(base_resp, f"base {method.upper()} {path} {where}")
            _require_mapping(cand_resp, f"candidate {method.upper()} {path} {where}")
            self._compare_content(
                path, method, where, _content(base_resp), _content(cand_resp), "response"
            )

    def _compare_content(
        self,
        path: str,
        method: str,
        where: str,
        base_content: Mapping,
        cand_content: Mapping,
        direction: str,
    ) -> None:
        for media in sorted(set(base_content) | set(cand_content)):
            media_where = f"{where} {media}"
            if media not in cand_content:
                self.add("media_type_removed", True, path, method, media_where, f"{media} removed")
                continue
            if media not in base_content:
                self.add("media_type_added", False, path, method, media_where, f"{media} added")
                continue
            base_media = self.deref("base", base_content[media])
            cand_media = self.deref("candidate", cand_content[media])
            _require_mapping(base_media, f"base {method.upper()} {path} {media_where}")
            _require_mapping(cand_media, f"candidate {method.upper()} {path} {media_where}")
            self._compare_schema_pair(
                path,
                method,
                media_where,
                base_media.get("schema"),
                cand_media.get("schema"),
                direction,
            )

    # -- schemas --------------------------------------------------------------

    def _compare_schema_pair(
        self,
        path: str,
        method: str,
        where: str,
        base_schema: object,
        cand_schema: object,
        direction: str,
    ) -> None:
        """Compare two schemas; a schema missing on either side is skipped."""
        if base_schema is None or cand_schema is None:
            return
        base = self.deref("base", base_schema)
        cand = self.deref("candidate", cand_schema)
        if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
            return
        self._compare_schema(path, method, where, "", base, cand, direction)

    def _compare_schema(
        self,
        path: str,
        method: str,
        where: str,
        field: str,
        base: Mapping,
        cand: Mapping,
        direction: str,
    ) -> None:
        key = (id(base), id(cand))
        if key in self._active:
            return
        self._active.add(key)
        try:
            self._compare_schema_body(path, method, where, field, base, cand, direction)
        finally:
            self._active.discard(key)

    def _compare_schema_body(
        self,
        path: str,
        method: str,
        where: str,
        field: str,
        base: Mapping,
        cand: Mapping,
        direction: str,
    ) -> None:
        here = f"{where} field {field}" if field else where
        if "type" in base and "type" in cand and base["type"] != cand["type"]:
            self.add(
                "type_changed",
                True,
                path,
                method,
                here,
                f"{here} type changed from {base['type']!r} to {cand['type']!r}",
            )
        self._compare_enum(path, method, here, base.get("enum"), cand.get("enum"))

        base_props = _schema_properties(base)
        cand_props = _schema_properties(cand)
        base_required = _schema_required(base)
        cand_required = _schema_required(cand)
        for name in sorted(set(base_props) | set(cand_props)):
            sub_field = f"{field}.{name}" if field else name
            sub_where = f"{where} field {sub_field}"
            if name not in cand_props:
                self.add(
                    "field_removed",
                    direction == "response",
                    path,
                    method,
                    sub_where,
                    f"{sub_where} removed",
                )
                continue
            if name not in base_props:
                required = name in cand_required and direction == "request"
                self.add(
                    "field_added",
                    required,
                    path,
                    method,
                    sub_where,
                    f"{sub_where} added" + (" as required" if name in cand_required else " as optional"),
                )
                continue
            was, now = name in base_required, name in cand_required
            if not was and now:
                self.add(
                    "field_required",
                    direction == "request",
                    path,
                    method,
                    sub_where,
                    f"{sub_where} became required",
                )
            elif was and not now:
                self.add(
                    "field_optional",
                    direction == "response",
                    path,
                    method,
                    sub_where,
                    f"{sub_where} became optional",
                )
            base_sub = self.deref("base", base_props[name])
            cand_sub = self.deref("candidate", cand_props[name])
            if isinstance(base_sub, Mapping) and isinstance(cand_sub, Mapping):
                self._compare_schema(path, method, where, sub_field, base_sub, cand_sub, direction)

        base_items = self.deref("base", base.get("items"))
        cand_items = self.deref("candidate", cand.get("items"))
        if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
            self._compare_schema(
                path, method, where, f"{field}[]" if field else "[]", base_items, cand_items, direction
            )

    def _compare_enum(
        self, path: str, method: str, here: str, base_enum: object, cand_enum: object
    ) -> None:
        if base_enum is None and cand_enum is None:
            return
        if cand_enum is None:
            self.add("enum_widened", False, path, method, here, f"{here} enum removed")
            return
        if not isinstance(cand_enum, list):
            return
        if base_enum is None:
            self.add("enum_narrowed", True, path, method, here, f"{here} enum added")
            return
        if not isinstance(base_enum, list):
            return
        removed = [value for value in base_enum if value not in cand_enum]
        added = [value for value in cand_enum if value not in base_enum]
        if removed:
            self.add(
                "enum_narrowed",
                True,
                path,
                method,
                here,
                f"{here} enum values removed: {_show(removed)}",
            )
        if added:
            self.add(
                "enum_widened",
                False,
                path,
                method,
                here,
                f"{here} enum values added: {_show(added)}",
            )


def _mapping(owner: Mapping, key: str, label: str) -> Mapping:
    value = owner.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label}: {key!r} must be an object")
    return value


def _require_mapping(value: object, label: str) -> None:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {value!r}")


def _is_required(parameter: Mapping, location: str) -> bool:
    return location == "path" or parameter.get("required") is True


def _body_required(body: Mapping | None) -> bool:
    return body is not None and body.get("required") is True


def _content(body_or_response: Mapping | None) -> Mapping:
    if body_or_response is None:
        return {}
    content = body_or_response.get("content")
    if content is None:
        return {}
    if not isinstance(content, Mapping):
        raise ValueError("'content' must be an object")
    return content


def _schema_properties(schema: Mapping) -> Mapping:
    props = schema.get("properties")
    return props if isinstance(props, Mapping) else {}


def _schema_required(schema: Mapping) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}


def _show(values: list) -> str:
    return ", ".join(repr(value) for value in values)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return the sorted change report."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    comparison = _Comparison(base, candidate)
    comparison.compare_paths()
    changes = sorted(
        comparison.changes,
        key=lambda change: (
            change.path,
            change.method or "",
            change.where,
            change.kind,
            change.message,
        ),
    )
    return OpenApiDiff(changes=tuple(changes))
