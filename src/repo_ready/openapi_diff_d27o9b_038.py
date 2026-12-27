"""OpenAPI 3.x subset comparator that separates breaking from non-breaking changes.

:func:`diff_openapi` compares two in-memory OpenAPI documents (``dict``) and
returns a :class:`DiffResult` holding deterministically sorted
:class:`Change` records plus a ``has_breaking_changes`` gate verdict.

Compared subset: paths, HTTP methods, parameters (merged path-level and
operation-level, keyed by ``(in, name)``), request bodies and their media
types, response status codes and their media types, and JSON schemas
(``type``, ``enum``, ``properties``, ``required``, ``items``) recursively,
including local ``#/...`` ``$ref`` targets.  Other keywords (``allOf``,
``oneOf``, ``format``, ``additionalProperties``, ...) are not compared.

"Request" and "response" schemas have opposite rules:

- Request fields/parameters: adding a required one, making one required, or
  removing one is breaking; adding an optional one or making one optional is not.
- Response properties: removing one is breaking; adding one is not.
- Enums (both sides): constraining an enum (adding one where there was none,
  or removing values from it) is breaking; widening it (removing the enum,
  adding values) is not.
- Type changes are always breaking.
- Removed paths, methods, status codes, parameters and media types are breaking;
  added ones are not, except a newly added required parameter or request body.

Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "Change",
    "DiffResult",
    "diff_openapi",
]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

# Every change kind and whether it is breaking for API clients.
CHANGE_KINDS: dict[str, bool] = {
    "path_removed": True,
    "path_added": False,
    "operation_removed": True,
    "operation_added": False,
    "parameter_removed": True,
    "parameter_added_required": True,
    "parameter_added": False,
    "parameter_became_required": True,
    "parameter_became_optional": False,
    "request_body_removed": True,
    "request_body_added_required": True,
    "request_body_added": False,
    "request_body_became_required": True,
    "request_body_became_optional": False,
    "request_media_type_removed": True,
    "request_media_type_added": False,
    "response_removed": True,
    "response_added": False,
    "response_media_type_removed": True,
    "response_media_type_added": False,
    "request_field_removed": True,
    "request_field_added_required": True,
    "request_field_added": False,
    "request_field_became_required": True,
    "request_field_became_optional": False,
    "response_property_removed": True,
    "response_property_added": False,
    "type_changed": True,
    "enum_added": True,
    "enum_removed": False,
    "enum_value_removed": True,
    "enum_value_added": False,
}
BREAKING_KINDS = frozenset(k for k, breaking in CHANGE_KINDS.items() if breaking)


@dataclass(frozen=True)
class Change:
    """One difference between base and candidate.

    ``path`` is the API path, ``method`` is the lower-case HTTP method or
    ``None`` for path-level changes, and ``location`` names the element that
    changed (e.g. ``GET /users parameter query:limit``).
    """

    kind: str
    path: str
    method: str | None
    location: str
    breaking: bool
    detail: str = ""

    def sort_key(self) -> tuple[str, str, str, str, str]:
        return (self.path, self.method or "", self.location, self.kind, self.detail)


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records plus the gate verdict."""

    changes: tuple[Change, ...] = field(default_factory=tuple)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.breaking for c in self.changes)


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> DiffResult:
    """Compare ``base`` to ``candidate`` and classify every difference."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    collector = _Collector(base, candidate)
    collector.run()
    changes = tuple(sorted(collector.changes, key=Change.sort_key))
    return DiffResult(changes=changes)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


class _Collector:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.spec_b = base
        self.spec_c = candidate
        self.changes: list[Change] = []

    def _add(
        self,
        kind: str,
        path: str,
        method: str | None,
        location: str,
        detail: str = "",
    ) -> None:
        self.changes.append(
            Change(
                kind=kind,
                path=path,
                method=method,
                location=location,
                breaking=CHANGE_KINDS[kind],
                detail=detail,
            )
        )

    # ----- document structure -------------------------------------------------

    def run(self) -> None:
        paths_b = _as_dict(self.spec_b.get("paths"))
        paths_c = _as_dict(self.spec_c.get("paths"))
        for path in sorted(set(paths_b) | set(paths_c)):
            if path not in paths_c:
                self._add("path_removed", path, None, path)
            elif path not in paths_b:
                self._add("path_added", path, None, path)
            else:
                self._diff_path(path, _as_dict(paths_b[path]), _as_dict(paths_c[path]))

    def _diff_path(self, path: str, item_b: dict, item_c: dict) -> None:
        ops_b = {m: item_b[m] for m in HTTP_METHODS if m in item_b}
        ops_c = {m: item_c[m] for m in HTTP_METHODS if m in item_c}
        for method in sorted(set(ops_b) | set(ops_c)):
            if method not in ops_c:
                self._add("operation_removed", path, method, f"{method.upper()} {path}")
            elif method not in ops_b:
                self._add("operation_added", path, method, f"{method.upper()} {path}")
            else:
                self._diff_operation(
                    path, method, item_b, _as_dict(ops_b[method]), item_c, _as_dict(ops_c[method])
                )

    def _diff_operation(
        self, path: str, method: str, item_b: dict, op_b: dict, item_c: dict, op_c: dict
    ) -> None:
        loc = f"{method.upper()} {path}"
        self._diff_parameters(
            path, method, loc, self._parameters(item_b, op_b), self._parameters(item_c, op_c)
        )
        self._diff_request_body(path, method, loc, op_b.get("requestBody"), op_c.get("requestBody"))
        resp_b = _as_dict(op_b.get("responses"))
        resp_c = _as_dict(op_c.get("responses"))
        for code in sorted(set(resp_b) | set(resp_c), key=str):
            rloc = f"{loc} response {code}"
            if code not in resp_c:
                self._add("response_removed", path, method, rloc)
            elif code not in resp_b:
                self._add("response_added", path, method, rloc)
            else:
                self._diff_content(
                    path,
                    method,
                    rloc,
                    "response",
                    _as_dict(_as_dict(resp_b[code]).get("content")),
                    _as_dict(_as_dict(resp_c[code]).get("content")),
                )

    @staticmethod
    def _parameters(item: dict, op: dict) -> dict[tuple[str, str], dict]:
        merged: dict[tuple[str, str], dict] = {}
        for param in _as_list(item.get("parameters")) + _as_list(op.get("parameters")):
            p = _as_dict(param)
            merged[(str(p.get("in")), str(p.get("name")))] = p
        return merged

    @staticmethod
    def _is_required(param: dict) -> bool:
        return True if param.get("in") == "path" else bool(param.get("required", False))

    def _diff_parameters(
        self,
        path: str,
        method: str,
        loc: str,
        params_b: dict[tuple[str, str], dict],
        params_c: dict[tuple[str, str], dict],
    ) -> None:
        for key in sorted(set(params_b) | set(params_c)):
            where, name = key
            ploc = f"{loc} parameter {where}:{name}"
            if key not in params_c:
                self._add("parameter_removed", path, method, ploc)
                continue
            if key not in params_b:
                kind = "parameter_added_required" if self._is_required(params_c[key]) else "parameter_added"
                self._add(kind, path, method, ploc)
                continue
            req_b = self._is_required(params_b[key])
            req_c = self._is_required(params_c[key])
            if not req_b and req_c:
                self._add("parameter_became_required", path, method, ploc)
            elif req_b and not req_c:
                self._add("parameter_became_optional", path, method, ploc)
            self._diff_schema(
                _as_dict(params_b[key].get("schema")),
                _as_dict(params_c[key].get("schema")),
                ploc,
                "request",
                path,
                method,
                frozenset(),
            )

    def _diff_request_body(self, path: str, method: str, loc: str, body_b: Any, body_c: Any) -> None:
        rloc = f"{loc} requestBody"
        if body_b is None and body_c is None:
            return
        if body_c is None:
            self._add("request_body_removed", path, method, rloc)
            return
        if body_b is None:
            kind = "request_body_added_required" if _as_dict(body_c).get("required") else "request_body_added"
            self._add(kind, path, method, rloc)
            return
        req_b = bool(_as_dict(body_b).get("required", False))
        req_c = bool(_as_dict(body_c).get("required", False))
        if not req_b and req_c:
            self._add("request_body_became_required", path, method, rloc)
        elif req_b and not req_c:
            self._add("request_body_became_optional", path, method, rloc)
        self._diff_content(
            path,
            method,
            rloc,
            "request",
            _as_dict(_as_dict(body_b).get("content")),
            _as_dict(_as_dict(body_c).get("content")),
        )

    def _diff_content(
        self,
        path: str,
        method: str,
        loc: str,
        side: str,
        content_b: dict,
        content_c: dict,
    ) -> None:
        for media in sorted(set(content_b) | set(content_c)):
            mloc = f"{loc} {media}"
            if media not in content_c:
                self._add(f"{side}_media_type_removed", path, method, mloc)
            elif media not in content_b:
                self._add(f"{side}_media_type_added", path, method, mloc)
            else:
                self._diff_schema(
                    _as_dict(_as_dict(content_b[media]).get("schema")),
                    _as_dict(_as_dict(content_c[media]).get("schema")),
                    mloc,
                    side,
                    path,
                    method,
                    frozenset(),
                )

    # ----- schemas --------------------------------------------------------------

    @staticmethod
    def _deref(spec: Mapping[str, Any], schema: Any) -> Any:
        seen: set[str] = set()
        while isinstance(schema, dict) and isinstance(schema.get("$ref"), str):
            ref = schema["$ref"]
            if ref in seen or not ref.startswith("#/"):
                break
            seen.add(ref)
            node: Any = spec
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                node = node.get(token) if isinstance(node, dict) else None
            if node is None:
                break
            schema = node
        return schema

    def _diff_schema(
        self,
        raw_b: Any,
        raw_c: Any,
        loc: str,
        side: str,
        path: str,
        method: str,
        stack: frozenset[tuple[int, int]],
    ) -> None:
        b = self._deref(self.spec_b, raw_b)
        c = self._deref(self.spec_c, raw_c)
        if not isinstance(b, dict) or not isinstance(c, dict):
            return
        pair = (id(b), id(c))
        if pair in stack:  # recursive schema already being compared
            return
        stack = stack | {pair}

        if b.get("type") != c.get("type"):
            self._add(
                "type_changed",
                path,
                method,
                loc,
                f"{b.get('type')!r} -> {c.get('type')!r}",
            )

        enum_b, enum_c = b.get("enum"), c.get("enum")
        if enum_b is None and enum_c is not None:
            self._add("enum_added", path, method, loc, f"values={_fmt(enum_c)}")
        elif enum_b is not None and enum_c is None:
            self._add("enum_removed", path, method, loc)
        elif enum_b is not None and enum_c is not None:
            removed = [v for v in enum_b if v not in enum_c]
            added = [v for v in enum_c if v not in enum_b]
            if removed:
                self._add("enum_value_removed", path, method, loc, f"removed={_fmt(removed)}")
            if added:
                self._add("enum_value_added", path, method, loc, f"added={_fmt(added)}")

        props_b = _as_dict(b.get("properties"))
        props_c = _as_dict(c.get("properties"))
        req_b = {r for r in _as_list(b.get("required")) if isinstance(r, str)}
        req_c = {r for r in _as_list(c.get("required")) if isinstance(r, str)}
        is_request = side == "request"
        for name in sorted(set(props_b) | set(props_c)):
            floc = f"{loc}.{name}"
            if name not in props_c:
                kind = "request_field_removed" if is_request else "response_property_removed"
                self._add(kind, path, method, floc)
                continue
            if name not in props_b:
                if not is_request:
                    self._add("response_property_added", path, method, floc)
                elif name in req_c:
                    self._add("request_field_added_required", path, method, floc)
                else:
                    self._add("request_field_added", path, method, floc)
                continue
            if is_request:
                if name in req_c and name not in req_b:
                    self._add("request_field_became_required", path, method, floc)
                elif name in req_b and name not in req_c:
                    self._add("request_field_became_optional", path, method, floc)
            self._diff_schema(props_b[name], props_c[name], floc, side, path, method, stack)

        if "items" in b and "items" in c:
            self._diff_schema(b["items"], c["items"], f"{loc}[]", side, path, method, stack)


def _fmt(values: Any) -> str:
    return ", ".join(repr(v) for v in values)
