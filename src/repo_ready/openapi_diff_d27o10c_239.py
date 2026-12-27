"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes the base and candidate
documents as mappings (as returned by :func:`json.loads`) and covers this
subset of the specification:

* ``paths`` and the HTTP methods declared under each path;
* ``parameters`` (path-level, overridden by operation-level, matched by
  ``(in, name)``), with their ``required`` flag and ``schema``;
* ``requestBody`` with its ``required`` flag and ``content`` schemas;
* ``responses`` by status code, with their ``content`` schemas;
* schemas: ``type``, ``enum``, ``properties``, ``required`` and ``items``,
  compared recursively, so nested object and array fields are diffed too.
  A newly added property or parameter is reported once, without diffing its
  own schema, and ``items`` is diffed only when both sides declare it.

Local ``$ref`` pointers (``#/components/...``) are resolved in both documents.
Other schema keywords (``allOf``, ``format``, ...) are ignored.

Every difference becomes a :class:`ChangeRecord` with a ``breaking`` flag.
Schema direction matters: request schemas are what clients send and response
schemas are what clients read, so the same field change can be breaking in one
and harmless in the other.  The rules are:

* removed paths, methods, responses, media types and response properties are
  breaking; a removed parameter, request body or request field is not;
* a new required parameter, request body or request field is breaking; a new
  optional one is not;
* a parameter, request body or request field that became required is breaking,
  and one that became optional is not; for response properties the reverse
  holds, because clients may read a field that is no longer guaranteed;
* a changed ``type`` is breaking, and so is an ``enum`` that loses a value or
  appears where there was none; an ``enum`` that gains a value or is removed
  entirely is not;
* added paths, methods, responses, media types and response properties are not
  breaking.

:func:`compare_openapi` returns the records sorted deterministically and sets
``has_breaking_changes`` as the gate verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffResult",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Every kind of change record this module can produce, in report order.
CHANGE_KINDS = (
    "path_added",
    "path_removed",
    "operation_added",
    "operation_removed",
    "parameter_added",
    "parameter_removed",
    "parameter_became_required",
    "parameter_became_optional",
    "request_body_added",
    "request_body_removed",
    "request_body_became_required",
    "request_body_became_optional",
    "media_type_added",
    "media_type_removed",
    "response_added",
    "response_removed",
    "schema_type_changed",
    "enum_narrowed",
    "enum_widened",
    "property_added",
    "property_removed",
    "field_became_required",
    "field_became_optional",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

# Direction of a schema: request schemas are sent by clients, response
# schemas are read by clients.
_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method; ``status`` the response status
    code; ``parameter`` and ``location`` the parameter name and ``in`` value;
    ``media_type`` the content media type; ``field`` a JSON pointer from the
    schema root to the changed schema node (``""`` for the root itself).
    Fields that do not apply to a change are ``None``.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None = None
    status: str | None = None
    parameter: str | None = None
    location: str | None = None
    media_type: str | None = None
    field: str | None = None
    message: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffResult:
    """The sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool


@dataclass(frozen=True)
class _Site:
    """Where a schema or parameter sits; copied onto every record it produces."""

    path: str
    method: str | None = None
    status: str | None = None
    parameter: str | None = None
    location: str | None = None
    media_type: str | None = None


def _mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _optional_mapping(value: object, label: str) -> Mapping:
    return {} if value is None else _mapping(value, label)


def _names(value: object, label: str) -> set[str]:
    if value is None:
        return set()
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        raise ValueError(f"{label} must be an array of strings")
    return set(value)


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _normal_type(value: object) -> object:
    if isinstance(value, list):
        return tuple(sorted(str(item) for item in value))
    return value


class _Comparison:
    """Carries both documents and collects the change records."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.docs = {"base": base, "candidate": candidate}
        self.changes: list[ChangeRecord] = []

    # -- helpers -----------------------------------------------------------

    def _resolve(self, side: str, node: object, label: str) -> tuple[object, str | None]:
        """Follow local ``$ref`` pointers; return the target and the first ref."""
        document = self.docs[side]
        first_ref: str | None = None
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"{label}: circular $ref {ref!r}")
            seen.add(ref)
            if first_ref is None:
                first_ref = ref
            node = document
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or token not in node:
                    raise ValueError(f"{label}: unresolved $ref {ref!r}")
                node = node[token]
        return node, first_ref

    def _add(self, kind: str, breaking: bool, site: _Site, field: str | None = None, message: str = "") -> None:
        self.changes.append(ChangeRecord(
            kind=kind,
            breaking=breaking,
            path=site.path,
            method=site.method,
            status=site.status,
            parameter=site.parameter,
            location=site.location,
            media_type=site.media_type,
            field=field,
            message=message,
        ))

    # -- schemas -----------------------------------------------------------

    def schema(
        self,
        base_schema: object,
        candidate_schema: object,
        direction: str,
        site: _Site,
        stack: tuple[tuple[str, str], ...] = (),
        pointer: str = "",
    ) -> None:
        """Record the differences between two schemas, recursing into fields."""
        label = f"{site.path} {site.method or ''}".strip()
        base_schema, base_ref = self._resolve("base", base_schema, f"base {label}")
        candidate_schema, candidate_ref = self._resolve("candidate", candidate_schema, f"candidate {label}")
        if base_ref is not None and candidate_ref is not None:
            # A recursive schema is compared once per pair of references.
            key = (base_ref, candidate_ref)
            if key in stack:
                return
            stack = (*stack, key)
        base = _optional_mapping(base_schema, f"base {label} schema")
        candidate = _optional_mapping(candidate_schema, f"candidate {label} schema")

        old_type = _normal_type(base.get("type"))
        new_type = _normal_type(candidate.get("type"))
        if old_type != new_type:
            self._add(
                "schema_type_changed", True, site, pointer,
                f"type changed from {old_type!r} to {new_type!r}",
            )
            return  # Fields of a schema whose type changed are not comparable.

        self._enum(base.get("enum"), candidate.get("enum"), site, pointer)

        old_props = _optional_mapping(base.get("properties"), f"base {label} 'properties'")
        new_props = _optional_mapping(candidate.get("properties"), f"candidate {label} 'properties'")
        old_required = _names(base.get("required"), f"base {label} 'required'")
        new_required = _names(candidate.get("required"), f"candidate {label} 'required'")

        for name in sorted(old_props):
            child = f"{pointer}/properties/{_escape(name)}"
            if name not in new_props:
                self._add(
                    "property_removed", direction == _RESPONSE, site, child,
                    f"property {name!r} was removed",
                )
                continue
            if name in old_required and name not in new_required:
                self._add(
                    "field_became_optional", direction == _RESPONSE, site, child,
                    f"property {name!r} is no longer required",
                )
            elif name not in old_required and name in new_required:
                self._add(
                    "field_became_required", direction == _REQUEST, site, child,
                    f"property {name!r} is now required",
                )
            self.schema(old_props[name], new_props[name], direction, site, stack, child)

        for name in sorted(new_props):
            if name in old_props:
                continue
            child = f"{pointer}/properties/{_escape(name)}"
            required = name in new_required
            # A new field has no earlier version to break, so its own schema is not diffed.
            self._add(
                "property_added", direction == _REQUEST and required, site, child,
                f"property {name!r} was added" + (" as required" if required else ""),
            )

        if "items" in base and "items" in candidate:
            self.schema(base["items"], candidate["items"], direction, site, stack, f"{pointer}/items")

    def _enum(self, old_values: object, new_values: object, site: _Site, pointer: str) -> None:
        if old_values is None and new_values is None:
            return
        if old_values is not None and not isinstance(old_values, list):
            raise ValueError(f"base {site.path}: 'enum' must be an array")
        if new_values is not None and not isinstance(new_values, list):
            raise ValueError(f"candidate {site.path}: 'enum' must be an array")
        if new_values is None:
            self._add("enum_widened", False, site, pointer, "enum removed")
            return
        if old_values is None:
            self._add("enum_narrowed", True, site, pointer, "enum added")
            return
        lost = [value for value in old_values if value not in new_values]
        gained = [value for value in new_values if value not in old_values]
        if lost:
            self._add("enum_narrowed", True, site, pointer, f"enum lost values {lost!r}")
        if gained:
            self._add("enum_widened", False, site, pointer, f"enum gained values {gained!r}")

    # -- parameters and operations ----------------------------------------

    def _parameters(self, side: str, declared: object, label: str) -> dict[tuple[str, str], Mapping]:
        """Map each parameter's ``(location, name)`` to its resolved object."""
        if declared is None:
            return {}
        if not isinstance(declared, list):
            raise ValueError(f"{side} {label}: 'parameters' must be an array")
        result: dict[tuple[str, str], Mapping] = {}
        for entry in declared:
            parameter, _ = self._resolve(side, entry, f"{side} {label}")
            parameter = _mapping(parameter, f"{side} {label} parameter")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"{side} {label}: parameter needs string 'name' and 'in'")
            result[(location, name)] = parameter
        return result

    @staticmethod
    def _is_required(parameter: Mapping) -> bool:
        return parameter.get("in") == "path" or parameter.get("required") is True

    def _operation(self, path: str, method: str, base_op: Mapping, base_shared: object,
                   cand_op: Mapping, cand_shared: object) -> None:
        label = f"{path} {method}"
        site = _Site(path=path, method=method)
        base_params = {
            **self._parameters("base", base_shared, label),
            **self._parameters("base", base_op.get("parameters"), label),
        }
        cand_params = {
            **self._parameters("candidate", cand_shared, label),
            **self._parameters("candidate", cand_op.get("parameters"), label),
        }
        for key in sorted(set(base_params) | set(cand_params)):
            location, name = key
            where = _Site(path, method, parameter=name, location=location)
            if key not in cand_params:
                self._add("parameter_removed", False, where, message=f"parameter {name!r} was removed")
                continue
            if key not in base_params:
                required = self._is_required(cand_params[key])
                self._add(
                    "parameter_added", required, where,
                    message=f"parameter {name!r} was added" + (" as required" if required else ""),
                )
                continue
            was, now = self._is_required(base_params[key]), self._is_required(cand_params[key])
            if was and not now:
                self._add("parameter_became_optional", False, where, message=f"parameter {name!r} is now optional")
            elif now and not was:
                self._add("parameter_became_required", True, where, message=f"parameter {name!r} is now required")
            self.schema(base_params[key].get("schema"), cand_params[key].get("schema"), _REQUEST, where)

        self._request_body(path, method, base_op.get("requestBody"), cand_op.get("requestBody"))
        self._responses(path, method, base_op.get("responses"), cand_op.get("responses"))

    def _media_types(self, side: str, content: object, label: str) -> dict[str, object]:
        mapping = _optional_mapping(content, f"{side} {label} 'content'")
        return {media: _optional_mapping(entry, f"{side} {label} media type {media!r}") for media, entry in mapping.items()}

    def _content(self, site: _Site, direction: str, base_content: object, cand_content: object, label: str) -> None:
        base_media = self._media_types("base", base_content, label)
        cand_media = self._media_types("candidate", cand_content, label)
        for media in sorted(set(base_media) | set(cand_media)):
            where = _Site(site.path, site.method, site.status, site.parameter, site.location, media)
            if media not in cand_media:
                self._add("media_type_removed", True, where, message=f"media type {media} was removed")
            elif media not in base_media:
                self._add("media_type_added", False, where, message=f"media type {media} was added")
            else:
                self.schema(base_media[media].get("schema"), cand_media[media].get("schema"), direction, where)

    def _request_body(self, path: str, method: str, base_body: object, cand_body: object) -> None:
        site = _Site(path, method)
        label = f"{path} {method} requestBody"
        if base_body is None and cand_body is None:
            return
        if base_body is None:
            cand = _mapping(self._resolve("candidate", cand_body, label)[0], label)
            required = cand.get("required") is True
            self._add(
                "request_body_added", required, site,
                message="request body was added" + (" as required" if required else ""),
            )
            return
        if cand_body is None:
            self._add("request_body_removed", False, site, message="request body was removed")
            return
        base = _mapping(self._resolve("base", base_body, label)[0], label)
        cand = _mapping(self._resolve("candidate", cand_body, label)[0], label)
        was, now = base.get("required") is True, cand.get("required") is True
        if now and not was:
            self._add("request_body_became_required", True, site, message="request body is now required")
        elif was and not now:
            self._add("request_body_became_optional", False, site, message="request body is now optional")
        self._content(site, _REQUEST, base.get("content"), cand.get("content"), label)

    def _responses(self, path: str, method: str, base_responses: object, cand_responses: object) -> None:
        label = f"{path} {method} responses"
        base_map = _optional_mapping(base_responses, f"base {label}")
        cand_map = _optional_mapping(cand_responses, f"candidate {label}")
        for status in sorted(set(base_map) | set(cand_map)):
            site = _Site(path, method, status=str(status))
            if status not in cand_map:
                self._add("response_removed", True, site, message=f"response {status} was removed")
                continue
            if status not in base_map:
                self._add("response_added", False, site, message=f"response {status} was added")
                continue
            base = _mapping(self._resolve("base", base_map[status], label)[0], label)
            cand = _mapping(self._resolve("candidate", cand_map[status], label)[0], label)
            self._content(site, _RESPONSE, base.get("content"), cand.get("content"), label)

    def _path_item(self, path: str, base_item: Mapping, cand_item: Mapping) -> None:
        base_methods = [m for m in HTTP_METHODS if m in base_item]
        cand_methods = [m for m in HTTP_METHODS if m in cand_item]
        for method in sorted(set(base_methods) | set(cand_methods), key=_METHOD_ORDER.__getitem__):
            if method not in cand_item:
                self._add("operation_removed", True, _Site(path, method), message=f"operation {method.upper()} {path} was removed")
                continue
            if method not in base_item:
                self._add("operation_added", False, _Site(path, method), message=f"operation {method.upper()} {path} was added")
                continue
            self._operation(
                path, method,
                _mapping(base_item[method], f"base {path} {method}"),
                base_item.get("parameters"),
                _mapping(cand_item[method], f"candidate {path} {method}"),
                cand_item.get("parameters"),
            )

    def run(self) -> None:
        base_paths = _optional_mapping(self.docs["base"].get("paths"), "base 'paths'")
        cand_paths = _optional_mapping(self.docs["candidate"].get("paths"), "candidate 'paths'")
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self._add("path_removed", True, _Site(path), message=f"path {path} was removed")
                continue
            if path not in base_paths:
                self._add("path_added", False, _Site(path), message=f"path {path} was added")
                continue
            self._path_item(
                path,
                _mapping(base_paths[path], f"base path {path!r}"),
                _mapping(cand_paths[path], f"candidate path {path!r}"),
            )


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.status or "",
        change.location or "",
        change.parameter or "",
        change.media_type or "",
        change.field or "",
        _KIND_ORDER[change.kind],
        change.message,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous OpenAPI document, as a mapping.
        candidate: The new OpenAPI document, as a mapping.

    Returns:
        An :class:`OpenApiDiffResult` whose ``changes`` are sorted by path,
        method, status, parameter location and name, media type, schema field,
        kind and message, and whose ``has_breaking_changes`` is true when any
        change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a part of the documented subset is malformed or a
            ``$ref`` is not local, cannot be resolved, or is circular.
    """
    if not isinstance(base, Mapping):
        raise TypeError(f"base must be a mapping, got {type(base).__name__}")
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    comparison = _Comparison(base, candidate)
    comparison.run()
    changes = tuple(sorted(comparison.changes, key=_sort_key))
    return OpenApiDiffResult(
        changes=changes,
        has_breaking_changes=any(change.breaking for change in changes),
    )
