import argparse
import ast
import builtins
import copy
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from analyzer import (
    EXECUTION_TIMEOUT,
    build_code_snippet,
    diagnose_runtime_error,
    diagnose_syntax_error,
    format_call_path,
    get_error_info,
    load_model,
    parse_traceback_frames,
    perform_ml_prediction,
    scan_path,
)


ERROR_KINDS = {"syntax", "runtime", "static", "timeout", "execution_failure"}

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | {
    "__name__",
    "__file__",
    "__doc__",
    "__package__",
    "__spec__",
    "__annotations__",
    "__builtins__",
    "__cached__",
}

_PROTOTYPES: dict[str, Any] = {
    "int": 0,
    "float": 0.0,
    "str": "",
    "bool": True,
    "bytes": b"",
    "list": [],
    "tuple": (),
    "dict": {},
    "set": set(),
    "none": None,
    "range": range(0),
}

_UNSAFE_ISOLATED_CALLS: frozenset[str] = frozenset(
    {
        "input",
        "open",
        "remove",
        "unlink",
        "rmdir",
        "rmtree",
        "system",
        "popen",
        "Popen",
        "run",
        "call",
        "check_call",
        "check_output",
        "sleep",
        "exit",
        "quit",
        "write_text",
        "write_bytes",
    }
)

_UNSAFE_ISOLATED_MODULES: frozenset[str] = frozenset(
    {"shutil", "subprocess", "socket", "urllib", "requests", "http", "sqlite3"}
)


class Palette:
    """Minimal ANSI color helper with automatic TTY/NO_COLOR fallback."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def magenta(self, text: str) -> str:
        return self._wrap("35", text)


# ============================================================
# CLI ARGUMENT PARSING
# ============================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bugscan",
        description="AI Bug Detective CLI — scan Python files or project folders for syntax and runtime bugs.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=".",
        help="Path to a .py file or project folder (defaults to current directory).",
    )
    parser.add_argument(
        "--syntax-only",
        action="store_true",
        help="Check Python syntax via AST without executing scripts.",
    )
    parser.add_argument(
        "--errors-only",
        action="store_true",
        help="Hide clean files and print only files with issues.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON for automation or editor integration.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=EXECUTION_TIMEOUT,
        help=f"Execution timeout per file in seconds (default: {EXECUTION_TIMEOUT}).",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="DIR1,DIR2",
        help="Comma-separated folder names to ignore in addition to defaults.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colors in terminal output.",
    )
    return parser.parse_args(argv)


def _parse_excludes(raw_excludes: list[str]) -> set[str] | None:
    extra: set[str] = set()
    for item in raw_excludes:
        for name in item.split(","):
            cleaned = name.strip()
            if cleaned:
                extra.add(cleaned)
    return extra or None


# ============================================================
# AST / SOURCE INDEX & TRACEBACK REASON ENGINE
# ============================================================


class _SourceIndex:
    """Cache parsed AST trees and source lines for files seen in tracebacks."""

    def __init__(self, primary_file: str, primary_code: str) -> None:
        self._primary_file = primary_file
        self._primary_code = primary_code
        self._sources: dict[str, str | None] = {}
        self._trees: dict[str, ast.AST | None] = {}

    def get_source(self, filepath: str) -> str | None:
        if filepath in self._sources:
            return self._sources[filepath]

        if filepath == self._primary_file or (
            self._primary_file != "<string>"
            and not filepath.startswith("<")
            and Path(filepath).name == Path(self._primary_file).name
        ):
            try:
                if (
                    filepath == self._primary_file
                    or Path(filepath).resolve() == Path(self._primary_file).resolve()
                ):
                    self._sources[filepath] = self._primary_code
                    return self._primary_code
            except OSError:
                pass

        if filepath and not filepath.startswith("<"):
            path = Path(filepath)
            if path.is_file():
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                    self._sources[filepath] = text
                    return text
                except OSError:
                    pass

        self._sources[filepath] = None
        return None

    def get_tree(self, filepath: str) -> ast.AST | None:
        if filepath in self._trees:
            return self._trees[filepath]
        src = self.get_source(filepath)
        if not src:
            self._trees[filepath] = None
            return None
        try:
            tree = ast.parse(src, filename=filepath)
        except SyntaxError:
            tree = None
        self._trees[filepath] = tree
        return tree


def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _call_target_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _node_covers_line(node: ast.AST, line_no: int) -> bool:
    start = getattr(node, "lineno", None)
    if start is None:
        return False
    end = getattr(node, "end_lineno", start) or start
    return start <= line_no <= end


def _find_call_on_line(
    tree: ast.AST | None,
    line_no: int,
    target_func: str,
) -> ast.Call | None:
    if tree is None:
        return None
    candidates: list[ast.Call] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _node_covers_line(node, line_no):
            candidates.append(node)
    if not candidates:
        return None

    exact = [c for c in candidates if _call_target_name(c) == target_func]
    if exact:
        exact.sort(key=lambda c: getattr(c, "lineno", 0), reverse=True)
        return exact[0]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _collect_literal_hints_before(
    tree: ast.AST | None,
    scope_func: str,
    before_line: int,
) -> dict[str, str]:
    """Collect simple variable -> literal hints visible before `before_line`."""
    if tree is None:
        return {}

    hints: dict[str, str] = {}

    def _literal_desc(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant):
            if node.value == 0:
                return "0"
            if node.value is None:
                return "None"
            if node.value == "":
                return "'' (empty string)"
            return repr(node.value)
        if isinstance(node, ast.List) and not node.elts:
            return "[] (empty list)"
        if isinstance(node, ast.Dict) and not node.keys:
            return "{} (empty dict)"
        if isinstance(node, ast.Tuple) and not node.elts:
            return "() (empty tuple)"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "set" and not node.args and not node.keywords:
                return "set() (empty set)"
            if node.func.id == "list" and not node.args and not node.keywords:
                return "[] (empty list)"
            if node.func.id == "dict" and not node.args and not node.keywords:
                return "{} (empty dict)"
        return None

    def _scan_stmts(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if getattr(stmt, "lineno", 0) >= before_line:
                continue
            if isinstance(stmt, ast.Assign):
                desc = _literal_desc(stmt.value)
                if desc is not None:
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            hints[target.id] = desc
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                desc = _literal_desc(stmt.value)
                if desc is not None and isinstance(stmt.target, ast.Name):
                    hints[stmt.target.id] = desc

    if isinstance(tree, ast.Module):
        _scan_stmts(tree.body)
        if scope_func != "<module>":
            for node in ast.walk(tree):
                if (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name == scope_func
                    and getattr(node, "lineno", 0) <= before_line
                    <= (getattr(node, "end_lineno", before_line) or before_line)
                ):
                    _scan_stmts(node.body)
                    break

    return hints


def _describe_call_args(call: ast.Call, hints: dict[str, str]) -> str:
    """Summarize notable arguments passed in a call node."""
    notes: list[str] = []
    for arg in list(call.args) + [kw.value for kw in call.keywords]:
        if isinstance(arg, ast.List) and not arg.elts:
            notes.append("an empty list `[]`")
        elif isinstance(arg, ast.Dict) and not arg.keys:
            notes.append("an empty dict `{}`")
        elif isinstance(arg, ast.Constant) and arg.value == 0 and type(arg.value) is int:
            notes.append("`0`")
        elif isinstance(arg, ast.Constant) and arg.value is None:
            notes.append("`None`")
        elif isinstance(arg, ast.Constant) and arg.value == "":
            notes.append("an empty string `''`")
        elif isinstance(arg, ast.Name) and arg.id in hints:
            notes.append(f"`{arg.id} = {hints[arg.id]}`")
    if not notes:
        return ""
    return " with " + ", ".join(notes)


def _explain_caller_frame(
    frame: dict[str, Any],
    next_frame: dict[str, Any],
    source_index: _SourceIndex,
) -> str:
    """Explain what happened on a non-leaf traceback frame that called into the next frame."""
    line = frame["line"]
    code = frame.get("code", "").strip()
    scope = frame.get("function", "<module>")
    next_func = next_frame.get("function", "<module>")
    next_short = next_frame.get("short_file", "<unknown>")
    next_line = next_frame.get("line", "?")
    scope_desc = "at module top-level" if scope == "<module>" else f"in `{scope}()`"

    tree = source_index.get_tree(frame["file"])
    call_node = _find_call_on_line(tree, line, next_func)

    if next_func in ("<listcomp>", "<dictcomp>", "<setcomp>", "<genexpr>"):
        reason = (
            f"Line {line} ({scope_desc}) evaluated a comprehension "
            f"(`{code}`), entering line {next_line}."
        )
    elif next_func == "<lambda>":
        reason = f"Line {line} ({scope_desc}) invoked a lambda expression (`{code}`)."
    elif call_node is not None:
        call_src = _safe_unparse(call_node) or f"{next_func}(...)"
        hints = _collect_literal_hints_before(tree, scope, line)
        arg_note = _describe_call_args(call_node, hints)
        reason = (
            f"Line {line} ({scope_desc}) called `{call_src}`{arg_note}, "
            f"passing execution to `{next_func}()` at {next_short}:{next_line}."
        )
    elif next_func == "<module>":
        reason = (
            f"Line {line} ({scope_desc}) executed `{code}`, "
            f"loading `{next_short}` at line {next_line}."
        )
    else:
        reason = (
            f"Line {line} ({scope_desc}) executed `{code}`, "
            f"which triggered `{next_func}()` at {next_short}:{next_line}."
        )

    repeat_count = frame.get("repeat_count")
    if repeat_count:
        reason += f" (Repeated {repeat_count} more times in a recursive loop.)"

    return reason


def _find_divisor_expr(tree: ast.AST | None, line_no: int) -> str:
    if tree is None:
        return ""
    for node in ast.walk(tree):
        if not _node_covers_line(node, line_no):
            continue
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Div, ast.FloorDiv, ast.Mod)
        ):
            return _safe_unparse(node.right)
        if isinstance(node, ast.AugAssign) and isinstance(
            node.op, (ast.Div, ast.FloorDiv, ast.Mod)
        ):
            return _safe_unparse(node.value)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "divmod"
            and len(node.args) >= 2
        ):
            return _safe_unparse(node.args[1])
    return ""


def _explain_crash_frame(
    frame: dict[str, Any],
    error_type: str,
    error_message: str,
    source_index: _SourceIndex,
) -> str:
    """Explain specifically why the final crash line failed."""
    line = frame["line"]
    code = frame.get("code", "").strip()
    func = frame.get("function", "<module>")
    tree = source_index.get_tree(frame["file"])

    if error_type == "ZeroDivisionError":
        denom = _find_divisor_expr(tree, line)
        if denom:
            if denom.startswith("len(") and denom.endswith(")"):
                seq_expr = denom[4:-1].strip()
                return (
                    f"Line {line} crashed because `{denom}` evaluated to 0 "
                    f"(`{seq_expr}` was empty), causing ZeroDivisionError."
                )
            return (
                f"Line {line} crashed because divisor `{denom}` evaluated to 0, "
                f"causing ZeroDivisionError."
            )
        return (
            f"Line {line} crashed because it attempted division or modulo by 0, "
            f"causing ZeroDivisionError."
        )

    if error_type == "NameError":
        match = re.search(r"name '([^']+)' is not defined", error_message)
        if match:
            return (
                f"Line {line} crashed because `{match.group(1)}` is not defined "
                f"in this scope, causing NameError."
            )

    if error_type == "UnboundLocalError":
        match = re.search(r"local variable '([^']+)'", error_message)
        if match:
            return (
                f"Line {line} crashed because local variable `{match.group(1)}` "
                f"was read before assignment inside `{func}()`, causing UnboundLocalError."
            )

    if error_type == "KeyError":
        key = error_message.strip() or "key"
        return (
            f"Line {line} crashed because dictionary key {key} was not found "
            f"when evaluating `{code}`, causing KeyError."
        )

    if error_type == "IndexError":
        idx_match = re.search(r"([A-Za-z_]\w*)\[([^\]]+)\]", code)
        if idx_match:
            seq_name, idx_expr = idx_match.group(1), idx_match.group(2)
            return (
                f"Line {line} crashed because index `{idx_expr}` is out of bounds "
                f"for `{seq_name}` ({error_message}), causing IndexError."
            )
        return f"Line {line} crashed because a sequence index was out of range ({error_message})."

    if error_type == "TypeError":
        return f"Line {line} crashed due to a type mismatch on `{code}`: {error_message}."

    if error_type == "ValueError":
        return f"Line {line} crashed because an invalid value was supplied on `{code}`: {error_message}."

    if error_type == "AttributeError":
        return f"Line {line} crashed because the target object lacked the requested attribute ({error_message})."

    if error_type == "RecursionError":
        return (
            f"Line {line} crashed because `{func}()` recursed past Python's maximum "
            f"call depth without reaching a base case."
        )

    return f"Line {line} crashed with {error_type}: {error_message}."


def _build_runtime_trace_steps(
    traceback_text: str,
    code: str,
    filepath: str,
    error_type: str,
    error_message: str,
    fallback_line: int | None = None,
    fallback_snippet: dict[str, Any] | None = None,
    fallback_reason: str = "",
) -> tuple[str, list[dict[str, Any]]]:
    """Build top-to-bottom call path and explained step list for a traceback."""
    frames = parse_traceback_frames(traceback_text, code=code, filepath=filepath)
    if not frames:
        if fallback_line:
            lines = code.splitlines()
            line_text = (
                lines[fallback_line - 1].strip()
                if 1 <= fallback_line <= len(lines)
                else ""
            )
            short_file = Path(filepath).name if filepath != "<string>" else "<string>"
            step = {
                "file": filepath,
                "short_file": short_file,
                "line": fallback_line,
                "function": "<module>",
                "code": line_text,
                "reason": fallback_reason or f"Line {fallback_line} failed: {error_message}",
                "code_snippet": fallback_snippet,
                "repeat_count": None,
            }
            return f"Line {fallback_line}", [step]
        return "", []

    source_index = _SourceIndex(primary_file=filepath, primary_code=code)
    steps: list[dict[str, Any]] = []
    total = len(frames)

    for idx, frame in enumerate(frames):
        if idx < total - 1:
            reason = _explain_caller_frame(frame, frames[idx + 1], source_index)
        else:
            reason = _explain_crash_frame(
                frame,
                error_type=error_type,
                error_message=error_message,
                source_index=source_index,
            )

        steps.append(
            {
                "file": frame["file"],
                "short_file": frame["short_file"],
                "line": frame["line"],
                "function": frame["function"],
                "code": frame["code"],
                "reason": reason,
                "code_snippet": frame.get("code_snippet"),
                "repeat_count": frame.get("repeat_count"),
            }
        )

    call_path = format_call_path(frames, filepath=filepath)
    return call_path, steps


# ============================================================
# STATIC AST + DATAFLOW + CALL-GRAPH BUG SCANNER
# ============================================================


@dataclass
class ValueInfo:
    """Lightweight abstract value tracked during AST inspection."""

    kind: str = "unknown"
    has_literal: bool = False
    literal: Any = None
    length: int | None = None
    keys: set[Any] | None = None
    keys_exact: bool = False
    tainted: bool = False
    defined_via: str = ""

    def clone(self) -> "ValueInfo":
        return ValueInfo(
            kind=self.kind,
            has_literal=self.has_literal,
            literal=self.literal,
            length=self.length,
            keys=set(self.keys) if self.keys is not None else None,
            keys_exact=self.keys_exact,
            tainted=self.tainted,
            defined_via=self.defined_via,
        )


def _unknown_val() -> ValueInfo:
    return ValueInfo(kind="unknown")


def _literal_value_info(val: Any) -> ValueInfo:
    if val is None:
        return ValueInfo(kind="none", has_literal=True, literal=None, defined_via="None")
    if isinstance(val, bool):
        return ValueInfo(kind="bool", has_literal=True, literal=val, defined_via=repr(val))
    if isinstance(val, int):
        return ValueInfo(kind="int", has_literal=True, literal=val, defined_via=repr(val))
    if isinstance(val, float):
        return ValueInfo(kind="float", has_literal=True, literal=val, defined_via=repr(val))
    if isinstance(val, str):
        return ValueInfo(
            kind="str",
            has_literal=True,
            literal=val,
            length=len(val),
            defined_via=repr(val),
        )
    if isinstance(val, bytes):
        return ValueInfo(
            kind="bytes",
            has_literal=True,
            literal=val,
            length=len(val),
            defined_via=repr(val),
        )
    return _unknown_val()


def _merge_values(a: ValueInfo | None, b: ValueInfo | None) -> ValueInfo:
    if a is None or b is None:
        return _unknown_val()
    if a.kind != b.kind:
        return _unknown_val()
    same_lit = a.has_literal and b.has_literal and a.literal == b.literal
    same_len = a.length if (a.length is not None and a.length == b.length) else None
    merged_keys = None
    keys_exact = False
    if a.keys_exact and b.keys_exact and a.keys is not None and b.keys is not None:
        merged_keys = a.keys & b.keys
        keys_exact = a.keys == b.keys
    return ValueInfo(
        kind=a.kind,
        has_literal=same_lit,
        literal=a.literal if same_lit else None,
        length=same_len,
        keys=merged_keys,
        keys_exact=keys_exact,
        tainted=a.tainted or b.tainted,
        defined_via=a.defined_via if same_lit else "",
    )


def _merge_envs(env_a: dict[str, ValueInfo], env_b: dict[str, ValueInfo]) -> dict[str, ValueInfo]:
    merged: dict[str, ValueInfo] = {}
    for name in env_a.keys() & env_b.keys():
        merged[name] = _merge_values(env_a[name], env_b[name])
    return merged


def _extract_target_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(node, ast.Name):
        names.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            names.update(_extract_target_names(elt))
    elif isinstance(node, ast.Starred):
        names.update(_extract_target_names(node.value))
    return names


def _extract_pattern_names(pattern: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(pattern, ast.MatchAs):
        if pattern.name:
            names.add(pattern.name)
        if pattern.pattern is not None:
            names.update(_extract_pattern_names(pattern.pattern))
    elif isinstance(pattern, ast.MatchStar):
        if pattern.name:
            names.add(pattern.name)
    elif isinstance(pattern, ast.MatchMapping):
        if pattern.rest:
            names.add(pattern.rest)
        for sub in pattern.patterns:
            names.update(_extract_pattern_names(sub))
    elif isinstance(pattern, ast.MatchSequence):
        for sub in pattern.patterns:
            names.update(_extract_pattern_names(sub))
    elif isinstance(pattern, ast.MatchClass):
        for sub in pattern.patterns + pattern.kwd_patterns:
            names.update(_extract_pattern_names(sub))
    elif isinstance(pattern, ast.MatchOr):
        for sub in pattern.patterns:
            names.update(_extract_pattern_names(sub))
    return names


def _collect_scope_bindings(stmts: list[ast.stmt]) -> tuple[set[str], set[str], bool]:
    """Collect (local_bindings, global_or_nonlocal_names, has_wildcard_import) in a scope."""
    locals_set: set[str] = set()
    nonlocal_set: set[str] = set()
    has_star_import = False

    def _visit(node: ast.AST) -> None:
        nonlocal has_star_import
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            locals_set.add(node.name)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, ast.Global):
            nonlocal_set.update(node.names)
            return
        if isinstance(node, ast.Nonlocal):
            nonlocal_set.update(node.names)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                locals_set.add(alias.asname or alias.name.split(".")[0])
            return
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    has_star_import = True
                else:
                    locals_set.add(alias.asname or alias.name)
            return
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                locals_set.update(_extract_target_names(tgt))
        elif isinstance(node, ast.AugAssign):
            locals_set.update(_extract_target_names(node.target))
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None or isinstance(node.target, ast.Name):
                locals_set.update(_extract_target_names(node.target))
        elif isinstance(node, ast.NamedExpr):
            locals_set.add(node.target.id)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            locals_set.update(_extract_target_names(node.target))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    locals_set.update(_extract_target_names(item.optional_vars))
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                locals_set.add(node.name)
        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                locals_set.update(_extract_target_names(tgt))
        elif hasattr(ast, "Match") and isinstance(node, ast.Match):
            for case in node.cases:
                locals_set.update(_extract_pattern_names(case.pattern))
        elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):
            if isinstance(node.name, ast.Name):
                locals_set.add(node.name.id)

        for child in ast.iter_child_nodes(node):
            _visit(child)

    for stmt in stmts:
        _visit(stmt)

    return locals_set - nonlocal_set, nonlocal_set, has_star_import


def _is_type_checking_guard(test: ast.AST) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _is_hashable_literal(val: Any) -> bool:
    return isinstance(val, (int, float, str, bool, bytes, type(None)))


def _is_numeric_kind(kind: str) -> bool:
    return kind in ("int", "float", "bool")


def _binop_symbol(op: ast.operator) -> str:
    return {
        ast.Add: "+",
        ast.Sub: "-",
        ast.Mult: "*",
        ast.Div: "/",
        ast.FloorDiv: "//",
        ast.Mod: "%",
        ast.Pow: "**",
        ast.LShift: "<<",
        ast.RShift: ">>",
        ast.BitOr: "|",
        ast.BitXor: "^",
        ast.BitAnd: "&",
        ast.MatMult: "@",
    }.get(type(op), "?")


def _cmp_symbol(op: ast.cmpop) -> str:
    return {
        ast.Lt: "<",
        ast.LtE: "<=",
        ast.Gt: ">",
        ast.GtE: ">=",
    }.get(type(op), "?")


def _check_binop_types(op: ast.operator, left: str, right: str) -> str | None:
    """Return TypeError message if `left op right` is guaranteed invalid, else None."""
    if left == "unknown" or right == "unknown":
        return None
    sym = _binop_symbol(op)
    if left == "none" or right == "none":
        return f"unsupported operand type(s) for {sym}: '{left if left != 'none' else 'NoneType'}' and '{right if right != 'none' else 'NoneType'}'"

    if isinstance(op, ast.Add):
        if _is_numeric_kind(left) and _is_numeric_kind(right):
            return None
        if left == right and left in ("str", "bytes", "list", "tuple"):
            return None
        if left == "str" and right != "str":
            return f'can only concatenate str (not "{right}") to str'
        if left == "list" and right != "list":
            return f'can only concatenate list (not "{right}") to list'
        if left == "tuple" and right != "tuple":
            return f'can only concatenate tuple (not "{right}") to tuple'
        return f"unsupported operand type(s) for +: '{left}' and '{right}'"

    if isinstance(op, ast.Sub):
        if _is_numeric_kind(left) and _is_numeric_kind(right):
            return None
        if left == "set" and right == "set":
            return None
        return f"unsupported operand type(s) for -: '{left}' and '{right}'"

    if isinstance(op, ast.Mult):
        if _is_numeric_kind(left) and _is_numeric_kind(right):
            return None
        if left in ("str", "bytes", "list", "tuple") and right in ("int", "bool"):
            return None
        if right in ("str", "bytes", "list", "tuple") and left in ("int", "bool"):
            return None
        return f"unsupported operand type(s) for *: '{left}' and '{right}'"

    if isinstance(op, (ast.Div, ast.FloorDiv, ast.Pow)):
        if _is_numeric_kind(left) and _is_numeric_kind(right):
            return None
        return f"unsupported operand type(s) for {sym}: '{left}' and '{right}'"

    if isinstance(op, ast.Mod):
        if _is_numeric_kind(left) and _is_numeric_kind(right):
            return None
        if left in ("str", "bytes"):
            return None
        return f"unsupported operand type(s) for %: '{left}' and '{right}'"

    if isinstance(op, ast.BitOr):
        if left in ("int", "bool") and right in ("int", "bool"):
            return None
        if left in ("set", "dict") and right == left:
            return None
        return f"unsupported operand type(s) for |: '{left}' and '{right}'"

    if isinstance(op, (ast.BitAnd, ast.BitXor)):
        if left in ("int", "bool") and right in ("int", "bool"):
            return None
        if left == "set" and right == "set":
            return None
        return f"unsupported operand type(s) for {sym}: '{left}' and '{right}'"

    if isinstance(op, (ast.LShift, ast.RShift)):
        if left in ("int", "bool") and right in ("int", "bool"):
            return None
        return f"unsupported operand type(s) for {sym}: '{left}' and '{right}'"

    return None


_ISINSTANCE_KIND_MAP: dict[str, str] = {
    "int": "int",
    "float": "float",
    "str": "str",
    "bool": "bool",
    "bytes": "bytes",
    "list": "list",
    "tuple": "tuple",
    "dict": "dict",
    "set": "set",
}


def _extract_isinstance_kinds(type_node: ast.AST) -> set[str] | None:
    if isinstance(type_node, ast.Name):
        mapped = _ISINSTANCE_KIND_MAP.get(type_node.id)
        return {mapped} if mapped else None
    if isinstance(type_node, ast.Tuple):
        kinds: set[str] = set()
        for elt in type_node.elts:
            sub = _extract_isinstance_kinds(elt)
            if sub is None:
                return None
            kinds.update(sub)
        return kinds or None
    return None


@dataclass
class _ScopeFrame:
    name: str
    kind: str  # "module" | "function" | "class"
    env: dict[str, ValueInfo]
    all_locals: set[str]
    nonlocals: set[str]
    assigned_so_far: set[str]
    maybe_assigned: set[str] = field(default_factory=set)
    has_star_import: bool = False
    is_module_top_level: bool = False
    # Guard sets active in the current block
    nonzero_vars: set[str] = field(default_factory=set)
    nonempty_vars: set[str] = field(default_factory=set)
    safe_keys: set[tuple[str, Any]] = field(default_factory=set)
    safe_indices: set[str] = field(default_factory=set)


class _StaticBugScanner:
    """Walk AST scopes with lightweight type/value tracking and call-site propagation."""

    def __init__(self, code: str, filepath: str) -> None:
        self.code = code
        self.filepath = filepath
        self.short_file = Path(filepath).name if filepath != "<string>" else "<string>"
        self.tree = ast.parse(code, filename=filepath)
        self.lines = code.splitlines()
        self.findings: list[dict[str, Any]] = []
        self._seen_keys: set[tuple[str, int, str]] = set()

        self.module_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        self.module_all_names: set[str] = set()
        self.caught_stack: list[set[str]] = []
        self.call_trace: list[dict[str, Any]] = []
        self.active_funcs: set[str] = set()

        # Pre-index module-level definitions so forward references inside functions resolve cleanly.
        mod_locals, mod_nonlocals, mod_star = _collect_scope_bindings(self.tree.body)
        self.module_all_names = mod_locals | mod_nonlocals
        self.module_has_star_import = mod_star
        for stmt in self.tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.module_defs[stmt.name] = stmt

    def scan(self) -> list[dict[str, Any]]:
        mod_env: dict[str, ValueInfo] = {}
        # Pre-populate function/class definitions as callable objects for top-level call checks.
        for stmt in self.tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                mod_env[stmt.name] = ValueInfo(kind="function", defined_via=f"def {stmt.name}")
            elif isinstance(stmt, ast.ClassDef):
                mod_env[stmt.name] = ValueInfo(kind="class", defined_via=f"class {stmt.name}")

        top_scope = _ScopeFrame(
            name="<module>",
            kind="module",
            env=mod_env,
            all_locals=self.module_all_names,
            nonlocals=set(),
            assigned_so_far=set(),
            has_star_import=self.module_has_star_import,
            is_module_top_level=True,
        )
        self._scan_block(self.tree.body, [top_scope])
        return self.findings

    def _is_caught(self, error_type: str) -> bool:
        for caught in self.caught_stack:
            if "*" in caught or "Exception" in caught or "BaseException" in caught:
                return True
            if error_type in caught:
                return True
            if error_type == "UnboundLocalError" and "NameError" in caught:
                return True
            if error_type in ("IndexError", "KeyError") and "LookupError" in caught:
                return True
            if error_type == "ZeroDivisionError" and "ArithmeticError" in caught:
                return True
        return False

    def _line_code(self, line_no: int) -> str:
        if 1 <= line_no <= len(self.lines):
            return self.lines[line_no - 1].strip()
        return ""

    def _report(
        self,
        error_type: str,
        line_no: int,
        message: str,
        reason: str,
        scopes: list[_ScopeFrame],
    ) -> None:
        if line_no < 1 or self._is_caught(error_type):
            return

        call_key = "->".join(str(c["line"]) for c in self.call_trace)
        dedup_key = (error_type, line_no, call_key)
        if dedup_key in self._seen_keys:
            return
        self._seen_keys.add(dedup_key)

        code_line = self._line_code(line_no)
        diag = diagnose_runtime_error(error_type, message, code_line=code_line)
        snippet = build_code_snippet(code=self.code, line_number=line_no)

        steps: list[dict[str, Any]] = []
        for caller in self.call_trace:
            steps.append(
                {
                    "file": self.filepath,
                    "short_file": self.short_file,
                    "line": caller["line"],
                    "function": caller["scope"],
                    "code": self._line_code(caller["line"]),
                    "reason": caller["reason"],
                    "code_snippet": build_code_snippet(
                        code=self.code, line_number=caller["line"], context=0
                    ),
                    "repeat_count": None,
                }
            )

        steps.append(
            {
                "file": self.filepath,
                "short_file": self.short_file,
                "line": line_no,
                "function": scopes[-1].name,
                "code": code_line,
                "reason": reason,
                "code_snippet": snippet,
                "repeat_count": None,
            }
        )

        call_path = " -> ".join(f"Line {s['line']}" for s in steps)
        self.findings.append(
            {
                "source": "static_ast",
                "file": self.filepath,
                "error_type": error_type,
                "message": message,
                "line": line_no,
                "call_path": call_path,
                "trace_steps": steps,
                "code_snippet": snippet,
                "ml_prediction": None,
                "confidence": None,
                "ml": None,
                "explanation": diag["explanation"],
                "solution": diag["solution"],
                "example": diag.get("example", ""),
                "traceback": "",
            }
        )

    def _lookup_name(self, name: str, scopes: list[_ScopeFrame]) -> ValueInfo | None:
        current = scopes[-1]
        if name in current.env:
            return current.env[name]
        # Walk lexical scopes (skipping class scopes for nested functions per Python scoping).
        for idx in range(len(scopes) - 2, -1, -1):
            sc = scopes[idx]
            if sc.kind == "class":
                continue
            if name in sc.env:
                return sc.env[name]
        return None

    def _is_name_defined(self, name: str, scopes: list[_ScopeFrame]) -> tuple[bool, str | None]:
        """Return (is_defined, error_kind_if_undefined)."""
        if name in _BUILTIN_NAMES:
            return True, None

        current = scopes[-1]
        if current.has_star_import or self.module_has_star_import:
            return True, None

        if name in current.assigned_so_far or name in current.maybe_assigned:
            return True, None

        if name in current.all_locals and current.kind == "function":
            return False, "UnboundLocalError"

        for idx in range(len(scopes) - 2, -1, -1):
            sc = scopes[idx]
            if sc.kind == "class":
                continue
            if sc.has_star_import:
                return True, None
            if sc.kind == "module":
                # Inside a function, module-level definitions anywhere in the file are valid.
                if current.kind != "module":
                    if name in self.module_all_names:
                        return True, None
                elif name in sc.assigned_so_far or name in sc.maybe_assigned:
                    return True, None
            else:
                if name in sc.all_locals or name in sc.assigned_so_far or name in sc.maybe_assigned:
                    return True, None

        return False, "NameError"

    def _bind_target(
        self,
        target: ast.AST,
        val: ValueInfo,
        scopes: list[_ScopeFrame],
    ) -> None:
        current = scopes[-1]
        if isinstance(target, ast.Name):
            current.assigned_so_far.add(target.id)
            current.env[target.id] = val
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            elts = target.elts
            has_star = any(isinstance(e, ast.Starred) for e in elts)
            if val.length is not None and val.kind in ("tuple", "list", "str", "bytes"):
                if not has_star and len(elts) != val.length:
                    line = getattr(target, "lineno", 1)
                    if val.length < len(elts):
                        msg = f"not enough values to unpack (expected {len(elts)}, got {val.length})"
                    else:
                        msg = f"too many values to unpack (expected {len(elts)})"
                    self._report(
                        "ValueError",
                        line,
                        msg,
                        f"Line {line} will fail with ValueError: {msg}.",
                        scopes,
                    )
                elif has_star and val.length < len(elts) - 1:
                    line = getattr(target, "lineno", 1)
                    msg = f"not enough values to unpack (expected at least {len(elts) - 1}, got {val.length})"
                    self._report(
                        "ValueError",
                        line,
                        msg,
                        f"Line {line} will fail with ValueError: {msg}.",
                        scopes,
                    )
            for elt in elts:
                self._bind_target(elt, _unknown_val(), scopes)
            return
        if isinstance(target, ast.Starred):
            self._bind_target(target.value, ValueInfo(kind="list"), scopes)
            return
        if isinstance(target, ast.Attribute):
            self._eval_expr(target.value, scopes)
            return
        if isinstance(target, ast.Subscript):
            obj_val = self._eval_expr(target.value, scopes)
            key_val = self._eval_expr(target.slice, scopes)
            if obj_val.kind == "dict" and not obj_val.tainted:
                if key_val.has_literal and _is_hashable_literal(key_val.literal):
                    if obj_val.keys is None:
                        obj_val.keys = set()
                    obj_val.keys.add(key_val.literal)
                else:
                    obj_val.keys_exact = False
                    obj_val.tainted = True
            elif obj_val.kind == "list":
                obj_val.tainted = True
                obj_val.length = None

    def _apply_guard(self, test: ast.AST, scopes: list[_ScopeFrame], invert: bool = False) -> None:
        """Record simple safety guards from `if` conditions."""
        current = scopes[-1]
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            self._apply_guard(test.operand, scopes, invert=not invert)
            return

        if isinstance(test, ast.BoolOp):
            if (isinstance(test.op, ast.And) and not invert) or (
                isinstance(test.op, ast.Or) and invert
            ):
                for val in test.values:
                    self._apply_guard(val, scopes, invert=invert)
            return

        if not invert and isinstance(test, ast.Name):
            current.nonzero_vars.add(test.id)
            current.nonempty_vars.add(test.id)
            return

        if (
            not invert
            and isinstance(test, ast.Call)
            and isinstance(test.func, ast.Name)
            and test.func.id == "isinstance"
            and len(test.args) == 2
            and isinstance(test.args[0], ast.Name)
        ):
            kinds = _extract_isinstance_kinds(test.args[1])
            if kinds:
                vname = test.args[0].id
                if len(kinds) == 1:
                    only_kind = next(iter(kinds))
                    existing = current.env.get(vname)
                    if existing and existing.kind == only_kind:
                        return
                    current.env[vname] = ValueInfo(kind=only_kind)
                else:
                    current.env[vname] = _unknown_val()
            return

        if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
            op = test.ops[0]
            left = test.left
            right = test.comparators[0]
            if not invert:
                if isinstance(op, ast.NotEq) and isinstance(right, ast.Constant) and right.value == 0:
                    if isinstance(left, ast.Name):
                        current.nonzero_vars.add(left.id)
                    elif (
                        isinstance(left, ast.Call)
                        and isinstance(left.func, ast.Name)
                        and left.func.id == "len"
                        and len(left.args) == 1
                        and isinstance(left.args[0], ast.Name)
                    ):
                        current.nonempty_vars.add(left.args[0].id)
                elif isinstance(op, (ast.Gt, ast.GtE)):
                    if (
                        isinstance(left, ast.Call)
                        and isinstance(left.func, ast.Name)
                        and left.func.id == "len"
                        and len(left.args) == 1
                        and isinstance(left.args[0], ast.Name)
                    ):
                        current.nonempty_vars.add(left.args[0].id)
                elif isinstance(op, ast.In) and isinstance(right, ast.Name):
                    kv = self._eval_expr(left, scopes)
                    if kv.has_literal and _is_hashable_literal(kv.literal):
                        current.safe_keys.add((right.id, kv.literal))
                elif isinstance(op, (ast.Lt, ast.LtE)) and isinstance(left, ast.Name):
                    # e.g. `if idx < len(items):`
                    if (
                        isinstance(right, ast.Call)
                        and isinstance(right.func, ast.Name)
                        and right.func.id == "len"
                        and len(right.args) == 1
                        and isinstance(right.args[0], ast.Name)
                    ):
                        current.safe_indices.add(f"{right.args[0].id}[{left.id}]")
            else:
                # Inverted guard, e.g., `if not items: return` -> after block `items` is nonempty
                if isinstance(op, ast.Eq) and isinstance(right, ast.Constant) and right.value == 0:
                    if isinstance(left, ast.Name):
                        current.nonzero_vars.add(left.id)
                    elif (
                        isinstance(left, ast.Call)
                        and isinstance(left.func, ast.Name)
                        and left.func.id == "len"
                        and len(left.args) == 1
                        and isinstance(left.args[0], ast.Name)
                    ):
                        current.nonempty_vars.add(left.args[0].id)
                elif isinstance(op, ast.Is) and isinstance(right, ast.Constant) and right.value is None:
                    if isinstance(left, ast.Name) and current.env.get(left.id, _unknown_val()).kind == "none":
                        current.env[left.id] = _unknown_val()

    def _eval_static_branch(self, test: ast.AST, scopes: list[_ScopeFrame]) -> bool | None:
        """Return True/False when an `if` guard is statically known."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            inner = self._eval_static_branch(test.operand, scopes)
            return None if inner is None else (not inner)

        if isinstance(test, ast.Name):
            val = self._lookup_name(test.id, scopes)
            if val is not None and not val.tainted:
                if val.has_literal:
                    return bool(val.literal)
                if val.length is not None:
                    return val.length > 0

        if (
            isinstance(test, ast.Call)
            and isinstance(test.func, ast.Name)
            and test.func.id == "isinstance"
            and len(test.args) == 2
            and isinstance(test.args[0], ast.Name)
        ):
            val = self._lookup_name(test.args[0].id, scopes)
            kinds = _extract_isinstance_kinds(test.args[1])
            if val is not None and val.kind != "unknown" and kinds:
                # Note: in Python, bool is a subclass of int.
                if val.kind == "bool" and "int" in kinds:
                    return True
                return val.kind in kinds

        if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
            op = test.ops[0]
            if (
                isinstance(test.left, ast.Name)
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value is None
            ):
                val = self._lookup_name(test.left.id, scopes)
                if val is not None and val.kind != "unknown":
                    if isinstance(op, ast.Is):
                        return val.kind == "none"
                    if isinstance(op, ast.IsNot):
                        return val.kind != "none"
        return None

    def _block_always_exits(self, stmts: list[ast.stmt]) -> bool:
        if not stmts:
            return False
        last = stmts[-1]
        return isinstance(last, (ast.Return, ast.Raise, ast.Continue, ast.Break))

    def _scan_block(self, stmts: list[ast.stmt], scopes: list[_ScopeFrame]) -> bool:
        """Scan statements in order; return True if control flow definitely exits."""
        for stmt in stmts:
            if self._scan_stmt(stmt, scopes):
                return True
        return False

    def _scan_stmt(self, stmt: ast.stmt, scopes: list[_ScopeFrame]) -> bool:
        current = scopes[-1]

        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                name = alias.asname or alias.name.split(".")[0]
                current.assigned_so_far.add(name)
                current.env[name] = ValueInfo(kind="module", defined_via=f"import {alias.name}")
            return

        if isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name == "*":
                    current.has_star_import = True
                else:
                    name = alias.asname or alias.name
                    current.assigned_so_far.add(name)
                    current.env[name] = _unknown_val()
            return

        if isinstance(stmt, (ast.Global, ast.Nonlocal, ast.Pass)):
            return False

        if isinstance(stmt, (ast.Break, ast.Continue)):
            return True

        if isinstance(stmt, ast.Expr):
            self._eval_expr(stmt.value, scopes)
            return False

        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                self._eval_expr(stmt.value, scopes)
            return True

        if isinstance(stmt, ast.Raise):
            if stmt.exc is not None:
                self._eval_expr(stmt.exc, scopes)
            if stmt.cause is not None:
                self._eval_expr(stmt.cause, scopes)
            return True

        if isinstance(stmt, ast.Assert):
            self._eval_expr(stmt.test, scopes)
            if stmt.msg is not None:
                self._eval_expr(stmt.msg, scopes)
            self._apply_guard(stmt.test, scopes)
            return False

        if isinstance(stmt, ast.Assign):
            val = self._eval_expr(stmt.value, scopes)
            for tgt in stmt.targets:
                self._bind_target(tgt, val.clone(), scopes)
            return

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                val = self._eval_expr(stmt.value, scopes)
                self._bind_target(stmt.target, val, scopes)
            else:
                if isinstance(stmt.target, ast.Name):
                    current.maybe_assigned.add(stmt.target.id)
            return

        if isinstance(stmt, ast.AugAssign):
            rhs = self._eval_expr(stmt.value, scopes)
            if isinstance(stmt.target, ast.Name):
                is_def, err_kind = self._is_name_defined(stmt.target.id, scopes)
                if not is_def and err_kind:
                    line = getattr(stmt, "lineno", 1)
                    if err_kind == "UnboundLocalError":
                        msg = f"cannot access local variable '{stmt.target.id}' where it is not associated with a value"
                        reason = f"Line {line} will fail with UnboundLocalError because `{stmt.target.id}` is modified before assignment."
                    else:
                        msg = f"name '{stmt.target.id}' is not defined"
                        reason = f"Line {line} will fail with NameError because `{stmt.target.id}` is not defined."
                    self._report(err_kind, line, msg, reason, scopes)
                    return
                lhs = self._lookup_name(stmt.target.id, scopes) or _unknown_val()
                self._check_binary_operation(
                    stmt.op, lhs, rhs, getattr(stmt, "lineno", 1), scopes, stmt.value
                )
                current.assigned_so_far.add(stmt.target.id)
                current.env[stmt.target.id] = _unknown_val()
            else:
                self._bind_target(stmt.target, _unknown_val(), scopes)
            return

        if isinstance(stmt, ast.Delete):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Subscript):
                    self._eval_expr(tgt.value, scopes)
                    self._eval_expr(tgt.slice, scopes)
                elif isinstance(tgt, ast.Attribute):
                    self._eval_expr(tgt.value, scopes)
            return

        if isinstance(stmt, ast.If):
            if _is_type_checking_guard(stmt.test):
                return False
            self._eval_expr(stmt.test, scopes)

            known_branch = self._eval_static_branch(stmt.test, scopes)
            if known_branch is True:
                self._apply_guard(stmt.test, scopes, invert=False)
                return self._scan_block(stmt.body, scopes)
            if known_branch is False:
                self._apply_guard(stmt.test, scopes, invert=True)
                return self._scan_block(stmt.orelse, scopes)

            saved_env = {k: v.clone() for k, v in current.env.items()}
            saved_assigned = set(current.assigned_so_far)
            saved_guards = (
                set(current.nonzero_vars),
                set(current.nonempty_vars),
                set(current.safe_keys),
                set(current.safe_indices),
            )

            self._apply_guard(stmt.test, scopes, invert=False)
            self._scan_block(stmt.body, scopes)
            then_env = current.env
            then_assigned = set(current.assigned_so_far)

            current.env = {k: v.clone() for k, v in saved_env.items()}
            current.assigned_so_far = set(saved_assigned)
            (
                current.nonzero_vars,
                current.nonempty_vars,
                current.safe_keys,
                current.safe_indices,
            ) = (set(g) for g in saved_guards)

            self._apply_guard(stmt.test, scopes, invert=True)
            self._scan_block(stmt.orelse, scopes)
            else_env = current.env
            else_assigned = set(current.assigned_so_far)

            current.env = _merge_envs(then_env, else_env)
            current.assigned_so_far = then_assigned & else_assigned
            current.maybe_assigned.update(then_assigned | else_assigned)
            (
                current.nonzero_vars,
                current.nonempty_vars,
                current.safe_keys,
                current.safe_indices,
            ) = saved_guards

            if self._block_always_exits(stmt.body) and not stmt.orelse:
                self._apply_guard(stmt.test, scopes, invert=True)
            return False

        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            iter_val = self._eval_expr(stmt.iter, scopes)
            line = getattr(stmt, "lineno", 1)
            if iter_val.kind in ("int", "float", "bool", "none"):
                type_lbl = "NoneType" if iter_val.kind == "none" else iter_val.kind
                msg = f"'{type_lbl}' object is not iterable"
                self._report(
                    "TypeError",
                    line,
                    msg,
                    f"Line {line} will fail with TypeError because `{type_lbl}` is not iterable in a `for` loop.",
                    scopes,
                )

            saved_env = {k: v.clone() for k, v in current.env.items()}
            self._bind_target(stmt.target, _unknown_val(), scopes)
            self._scan_block(stmt.body, scopes)
            self._scan_block(stmt.orelse, scopes)
            current.maybe_assigned.update(current.assigned_so_far)
            # Variables modified inside a loop cannot keep fixed literal lengths/values.
            for k in list(current.env.keys()):
                if k in saved_env and current.env[k] != saved_env[k]:
                    current.env[k] = _unknown_val()
            return

        if isinstance(stmt, ast.While):
            self._eval_expr(stmt.test, scopes)
            self._apply_guard(stmt.test, scopes, invert=False)
            self._scan_block(stmt.body, scopes)
            self._scan_block(stmt.orelse, scopes)
            current.maybe_assigned.update(current.assigned_so_far)
            return

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                self._eval_expr(item.context_expr, scopes)
                if item.optional_vars is not None:
                    self._bind_target(item.optional_vars, _unknown_val(), scopes)
            self._scan_block(stmt.body, scopes)
            return

        if isinstance(stmt, ast.Try) or (
            hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)
        ):
            caught: set[str] = set()
            for handler in stmt.handlers:
                if handler.type is None:
                    caught.add("*")
                elif isinstance(handler.type, ast.Name):
                    caught.add(handler.type.id)
                elif isinstance(handler.type, ast.Tuple):
                    for elt in handler.type.elts:
                        if isinstance(elt, ast.Name):
                            caught.add(elt.id)

            self.caught_stack.append(caught)
            try:
                self._scan_block(stmt.body, scopes)
            finally:
                self.caught_stack.pop()

            for handler in stmt.handlers:
                if handler.name:
                    current.assigned_so_far.add(handler.name)
                    current.env[handler.name] = _unknown_val()
                self._scan_block(handler.body, scopes)
            self._scan_block(stmt.orelse, scopes)
            self._scan_block(stmt.finalbody, scopes)
            current.maybe_assigned.update(current.assigned_so_far)
            return

        if hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            self._eval_expr(stmt.subject, scopes)
            for case in stmt.cases:
                pat_names = _extract_pattern_names(case.pattern)
                current.assigned_so_far.update(pat_names)
                for pn in pat_names:
                    current.env[pn] = _unknown_val()
                if case.guard is not None:
                    self._eval_expr(case.guard, scopes)
                self._scan_block(case.body, scopes)
            return

        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                self._eval_expr(dec, scopes)
            for dflt in stmt.args.defaults:
                self._eval_expr(dflt, scopes)
            for kd in stmt.args.kw_defaults:
                if kd is not None:
                    self._eval_expr(kd, scopes)

            current.assigned_so_far.add(stmt.name)
            current.env[stmt.name] = ValueInfo(kind="function", defined_via=f"def {stmt.name}")

            # Scan function standalone (all parameters unknown) only when not inside call propagation.
            if not self.call_trace:
                self._scan_function(stmt, scopes, arg_bindings=None)
            return

        if isinstance(stmt, ast.ClassDef):
            for base in stmt.bases:
                self._eval_expr(base, scopes)
            for kw in stmt.keywords:
                self._eval_expr(kw.value, scopes)
            for dec in stmt.decorator_list:
                self._eval_expr(dec, scopes)

            current.assigned_so_far.add(stmt.name)
            current.env[stmt.name] = ValueInfo(kind="class", defined_via=f"class {stmt.name}")

            cls_locals, cls_nonlocals, cls_star = _collect_scope_bindings(stmt.body)
            cls_scope = _ScopeFrame(
                name=stmt.name,
                kind="class",
                env={n: _unknown_val() for n in cls_locals},
                all_locals=cls_locals,
                nonlocals=cls_nonlocals,
                assigned_so_far=set(cls_locals),
                has_star_import=cls_star,
            )
            self._scan_block(stmt.body, scopes + [cls_scope])
            return

    def _scan_function(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        parent_scopes: list[_ScopeFrame],
        arg_bindings: dict[str, ValueInfo] | None,
    ) -> None:
        fn_locals, fn_nonlocals, fn_star = _collect_scope_bindings(fn.body)
        param_names: list[str] = []
        for arg in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
            param_names.append(arg.arg)
        if fn.args.vararg:
            param_names.append(fn.args.vararg.arg)
        if fn.args.kwarg:
            param_names.append(fn.args.kwarg.arg)

        fn_env: dict[str, ValueInfo] = {}
        for pname in param_names:
            if arg_bindings and pname in arg_bindings:
                fn_env[pname] = arg_bindings[pname].clone()
            else:
                fn_env[pname] = _unknown_val()

        fn_scope = _ScopeFrame(
            name=fn.name,
            kind="function",
            env=fn_env,
            all_locals=fn_locals | set(param_names),
            nonlocals=fn_nonlocals,
            assigned_so_far=set(param_names),
            has_star_import=fn_star,
        )
        self._scan_block(fn.body, parent_scopes + [fn_scope])

    def _check_binary_operation(
        self,
        op: ast.operator,
        left: ValueInfo,
        right: ValueInfo,
        line_no: int,
        scopes: list[_ScopeFrame],
        right_node: ast.AST | None = None,
    ) -> ValueInfo:
        current = scopes[-1]

        # Check division/modulo by zero first.
        if isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod)):
            is_zero = False
            denom_desc = _safe_unparse(right_node) if right_node is not None else ""
            is_len_call = (
                isinstance(right_node, ast.Call)
                and isinstance(right_node.func, ast.Name)
                and right_node.func.id == "len"
                and len(right_node.args) == 1
            )
            if is_len_call:
                arg_node = right_node.args[0]
                if not (isinstance(arg_node, ast.Name) and arg_node.id in current.nonempty_vars):
                    seq_val = self._eval_expr(arg_node, scopes)
                    if seq_val.length == 0 and not seq_val.tainted:
                        is_zero = True
            elif right.has_literal and right.literal == 0 and isinstance(right.literal, (int, float, bool)):
                if not (isinstance(right_node, ast.Name) and right_node.id in current.nonzero_vars):
                    is_zero = True
            if is_zero:
                msg = "division by zero" if isinstance(op, ast.Div) else "integer division or modulo by zero"
                hint = f"`{denom_desc}` evaluates to 0" if denom_desc else "the divisor evaluates to 0"
                self._report(
                    "ZeroDivisionError",
                    line_no,
                    msg,
                    f"Line {line_no} will fail with ZeroDivisionError because {hint}.",
                    scopes,
                )
                return _unknown_val()

        type_err = _check_binop_types(op, left.kind, right.kind)
        if type_err:
            sym = _binop_symbol(op)
            self._report(
                "TypeError",
                line_no,
                type_err,
                f"Line {line_no} will fail with TypeError because operator `{sym}` cannot combine `{left.kind}` and `{right.kind}`.",
                scopes,
            )
            return _unknown_val()

        # Constant fold simple arithmetic when both literals are known.
        if left.has_literal and right.has_literal:
            try:
                if isinstance(op, ast.Add) and left.kind == right.kind:
                    return _literal_value_info(left.literal + right.literal)
                if isinstance(op, ast.Sub) and _is_numeric_kind(left.kind) and _is_numeric_kind(right.kind):
                    return _literal_value_info(left.literal - right.literal)
                if isinstance(op, ast.Mult) and _is_numeric_kind(left.kind) and _is_numeric_kind(right.kind):
                    return _literal_value_info(left.literal * right.literal)
            except Exception:
                pass

        if _is_numeric_kind(left.kind) and _is_numeric_kind(right.kind):
            if isinstance(op, ast.Div) or left.kind == "float" or right.kind == "float":
                return ValueInfo(kind="float")
            return ValueInfo(kind="int")
        if left.kind == right.kind and left.kind in ("str", "list", "tuple"):
            return ValueInfo(kind=left.kind)
        return _unknown_val()

    def _eval_expr(self, expr: ast.AST, scopes: list[_ScopeFrame]) -> ValueInfo:
        current = scopes[-1]
        line = getattr(expr, "lineno", 1)

        if isinstance(expr, ast.Constant):
            return _literal_value_info(expr.value)

        if isinstance(expr, ast.JoinedStr):
            for val in expr.values:
                self._eval_expr(val, scopes)
            return ValueInfo(kind="str")

        if isinstance(expr, ast.FormattedValue):
            self._eval_expr(expr.value, scopes)
            if expr.format_spec is not None:
                self._eval_expr(expr.format_spec, scopes)
            return ValueInfo(kind="str")

        if isinstance(expr, ast.Name):
            is_def, err_kind = self._is_name_defined(expr.id, scopes)
            if not is_def and err_kind:
                if err_kind == "UnboundLocalError":
                    msg = f"cannot access local variable '{expr.id}' where it is not associated with a value"
                    reason = (
                        f"Line {line} will fail with UnboundLocalError because local variable "
                        f"`{expr.id}` is read before assignment in `{current.name}()`."
                    )
                else:
                    msg = f"name '{expr.id}' is not defined"
                    reason = (
                        f"Line {line} will fail with NameError because `{expr.id}` "
                        f"is not defined in this scope."
                    )
                self._report(err_kind, line, msg, reason, scopes)
                return _unknown_val()
            found = self._lookup_name(expr.id, scopes)
            return found if found is not None else _unknown_val()

        if isinstance(expr, ast.List):
            for elt in expr.elts:
                self._eval_expr(elt, scopes)
            has_star = any(isinstance(e, ast.Starred) for e in expr.elts)
            length = None if has_star else len(expr.elts)
            return ValueInfo(
                kind="list",
                length=length,
                defined_via="[]" if length == 0 else _safe_unparse(expr),
            )

        if isinstance(expr, ast.Tuple):
            for elt in expr.elts:
                self._eval_expr(elt, scopes)
            has_star = any(isinstance(e, ast.Starred) for e in expr.elts)
            length = None if has_star else len(expr.elts)
            return ValueInfo(
                kind="tuple",
                length=length,
                defined_via="()" if length == 0 else _safe_unparse(expr),
            )

        if isinstance(expr, ast.Set):
            for elt in expr.elts:
                self._eval_expr(elt, scopes)
            return ValueInfo(kind="set")

        if isinstance(expr, ast.Dict):
            keys: set[Any] = set()
            exact = True
            for k, v in zip(expr.keys, expr.values):
                self._eval_expr(v, scopes)
                if k is None:
                    exact = False
                else:
                    kv = self._eval_expr(k, scopes)
                    if kv.has_literal and _is_hashable_literal(kv.literal):
                        keys.add(kv.literal)
                    else:
                        exact = False
            return ValueInfo(
                kind="dict",
                length=len(keys) if exact else None,
                keys=keys if exact else None,
                keys_exact=exact,
                defined_via="{}" if exact and len(keys) == 0 else _safe_unparse(expr),
            )

        if isinstance(expr, ast.UnaryOp):
            operand = self._eval_expr(expr.operand, scopes)
            if isinstance(expr.op, ast.Not):
                return ValueInfo(kind="bool")
            if operand.kind in ("str", "list", "tuple", "dict", "set", "none"):
                type_lbl = "NoneType" if operand.kind == "none" else operand.kind
                msg = f"bad operand type for unary: '{type_lbl}'"
                self._report(
                    "TypeError",
                    line,
                    msg,
                    f"Line {line} will fail with TypeError: cannot apply unary operator to `{type_lbl}`.",
                    scopes,
                )
                return _unknown_val()
            if isinstance(expr.op, ast.USub) and operand.has_literal and isinstance(operand.literal, (int, float)):
                return _literal_value_info(-operand.literal)
            return ValueInfo(kind=operand.kind)

        if isinstance(expr, ast.BinOp):
            left = self._eval_expr(expr.left, scopes)
            right = self._eval_expr(expr.right, scopes)
            return self._check_binop_types_and_eval(expr, left, right, scopes)

        if isinstance(expr, ast.BoolOp):
            for val in expr.values:
                self._eval_expr(val, scopes)
            return _unknown_val()

        if isinstance(expr, ast.IfExp):
            self._eval_expr(expr.test, scopes)
            body_v = self._eval_expr(expr.body, scopes)
            else_v = self._eval_expr(expr.orelse, scopes)
            return _merge_values(body_v, else_v)

        if isinstance(expr, ast.Compare):
            left_val = self._eval_expr(expr.left, scopes)
            for op, comp in zip(expr.ops, expr.comparators):
                right_val = self._eval_expr(comp, scopes)
                if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    if left_val.kind != "unknown" and right_val.kind != "unknown":
                        both_num = _is_numeric_kind(left_val.kind) and _is_numeric_kind(right_val.kind)
                        same_ord = left_val.kind == right_val.kind and left_val.kind in (
                            "str",
                            "bytes",
                            "list",
                            "tuple",
                        )
                        if not both_num and not same_ord:
                            l_lbl = "NoneType" if left_val.kind == "none" else left_val.kind
                            r_lbl = "NoneType" if right_val.kind == "none" else right_val.kind
                            sym = _cmp_symbol(op)
                            msg = f"'{sym}' not supported between instances of '{l_lbl}' and '{r_lbl}'"
                            self._report(
                                "TypeError",
                                line,
                                msg,
                                f"Line {line} will fail with TypeError because `{sym}` cannot compare `{l_lbl}` and `{r_lbl}`.",
                                scopes,
                            )
                left_val = right_val
            return ValueInfo(kind="bool")

        if isinstance(expr, ast.Subscript):
            return self._eval_subscript(expr, scopes)

        if isinstance(expr, ast.Attribute):
            return self._eval_attribute(expr, scopes)

        if isinstance(expr, ast.Call):
            return self._eval_call(expr, scopes)

        if isinstance(expr, ast.NamedExpr):
            val = self._eval_expr(expr.value, scopes)
            self._bind_target(expr.target, val, scopes)
            return val

        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            self._eval_comprehension(expr.generators, [expr.elt], scopes)
            return ValueInfo(kind="list" if isinstance(expr, ast.ListComp) else "set" if isinstance(expr, ast.SetComp) else "unknown")

        if isinstance(expr, ast.DictComp):
            self._eval_comprehension(expr.generators, [expr.key, expr.value], scopes)
            return ValueInfo(kind="dict")

        if isinstance(expr, ast.Lambda):
            arg_names = {
                a.arg for a in expr.args.posonlyargs + expr.args.args + expr.args.kwonlyargs
            }
            if expr.args.vararg:
                arg_names.add(expr.args.vararg.arg)
            if expr.args.kwarg:
                arg_names.add(expr.args.kwarg.arg)
            lam_scope = _ScopeFrame(
                name="<lambda>",
                kind="function",
                env={n: _unknown_val() for n in arg_names},
                all_locals=arg_names,
                nonlocals=set(),
                assigned_so_far=arg_names,
            )
            self._eval_expr(expr.body, scopes + [lam_scope])
            return ValueInfo(kind="function")

        if isinstance(expr, ast.Slice):
            if expr.lower is not None:
                self._eval_expr(expr.lower, scopes)
            if expr.upper is not None:
                self._eval_expr(expr.upper, scopes)
            if expr.step is not None:
                self._eval_expr(expr.step, scopes)
            return _unknown_val()

        if isinstance(expr, ast.Await):
            self._eval_expr(expr.value, scopes)
            return _unknown_val()

        if isinstance(expr, (ast.Yield, ast.YieldFrom)):
            if expr.value is not None:
                self._eval_expr(expr.value, scopes)
            return _unknown_val()

        if isinstance(expr, ast.Starred):
            self._eval_expr(expr.value, scopes)
            return _unknown_val()

        return _unknown_val()

    def _check_binop_types_and_eval(
        self,
        expr: ast.BinOp,
        left: ValueInfo,
        right: ValueInfo,
        scopes: list[_ScopeFrame],
    ) -> ValueInfo:
        return self._check_binary_operation(
            expr.op, left, right, getattr(expr, "lineno", 1), scopes, expr.right
        )

    def _eval_comprehension(
        self,
        generators: list[ast.comprehension],
        body_exprs: list[ast.AST],
        scopes: list[_ScopeFrame],
    ) -> None:
        comp_locals: set[str] = set()
        comp_env: dict[str, ValueInfo] = {}
        comp_scope = _ScopeFrame(
            name="<comprehension>",
            kind="function",
            env=comp_env,
            all_locals=comp_locals,
            nonlocals=set(),
            assigned_so_far=set(),
        )
        active_scopes = scopes + [comp_scope]
        for gen in generators:
            iter_val = self._eval_expr(gen.iter, active_scopes)
            line = getattr(gen.iter, "lineno", 1)
            if iter_val.kind in ("int", "float", "bool", "none"):
                type_lbl = "NoneType" if iter_val.kind == "none" else iter_val.kind
                msg = f"'{type_lbl}' object is not iterable"
                self._report(
                    "TypeError",
                    line,
                    msg,
                    f"Line {line} will fail with TypeError because `{type_lbl}` is not iterable in comprehension.",
                    active_scopes,
                )
            names = _extract_target_names(gen.target)
            comp_locals.update(names)
            comp_scope.assigned_so_far.update(names)
            for n in names:
                comp_env[n] = _unknown_val()
            for cond in gen.ifs:
                self._eval_expr(cond, active_scopes)
        for be in body_exprs:
            self._eval_expr(be, active_scopes)

    def _eval_subscript(self, expr: ast.Subscript, scopes: list[_ScopeFrame]) -> ValueInfo:
        current = scopes[-1]
        line = getattr(expr, "lineno", 1)
        target_val = self._eval_expr(expr.value, scopes)
        slice_val = self._eval_expr(expr.slice, scopes)

        if isinstance(expr.slice, ast.Slice):
            return ValueInfo(kind=target_val.kind) if target_val.kind in ("list", "tuple", "str", "bytes") else _unknown_val()

        if target_val.kind in ("int", "float", "bool", "none", "function"):
            type_lbl = "NoneType" if target_val.kind == "none" else target_val.kind
            msg = f"'{type_lbl}' object is not subscriptable"
            self._report(
                "TypeError",
                line,
                msg,
                f"Line {line} will fail with TypeError because `{_safe_unparse(expr.value)}` is `{type_lbl}` and cannot be indexed with `[...]`.",
                scopes,
            )
            return _unknown_val()

        # Check `seq[len(seq)]` off-by-one IndexError even when length is unknown.
        if (
            isinstance(expr.value, ast.Name)
            and isinstance(expr.slice, ast.Call)
            and isinstance(expr.slice.func, ast.Name)
            and expr.slice.func.id == "len"
            and len(expr.slice.args) == 1
            and isinstance(expr.slice.args[0], ast.Name)
            and expr.slice.args[0].id == expr.value.id
            and "len" not in current.assigned_so_far
        ):
            msg = f"{target_val.kind if target_val.kind != 'unknown' else 'sequence'} index out of range"
            self._report(
                "IndexError",
                line,
                msg,
                f"Line {line} will fail with IndexError because `{expr.value.id}[len({expr.value.id})]` accesses past the last valid index `len(...) - 1`.",
                scopes,
            )
            return _unknown_val()

        # Known sequence bounds check
        if target_val.kind in ("list", "tuple", "str", "bytes") and not target_val.tainted:
            if (
                target_val.length is not None
                and slice_val.has_literal
                and type(slice_val.literal) is int
            ):
                idx = slice_val.literal
                guard_expr = _safe_unparse(expr)
                if guard_expr not in current.safe_indices and not (
                    isinstance(expr.value, ast.Name) and expr.value.id in current.nonempty_vars and idx == 0
                ):
                    if idx >= target_val.length or idx < -target_val.length:
                        seq_name = _safe_unparse(expr.value)
                        msg = f"{target_val.kind} index out of range"
                        self._report(
                            "IndexError",
                            line,
                            msg,
                            f"Line {line} will fail with IndexError because index `{idx}` is out of bounds for `{seq_name}` (length {target_val.length}).",
                            scopes,
                        )
            return _unknown_val()

        # Known dictionary key check
        if target_val.kind == "dict" and target_val.keys_exact and not target_val.tainted:
            if slice_val.has_literal and _is_hashable_literal(slice_val.literal):
                dict_name = expr.value.id if isinstance(expr.value, ast.Name) else ""
                if (
                    target_val.keys is not None
                    and slice_val.literal not in target_val.keys
                    and (dict_name, slice_val.literal) not in current.safe_keys
                ):
                    msg = repr(slice_val.literal)
                    self._report(
                        "KeyError",
                        line,
                        msg,
                        f"Line {line} will fail with KeyError because key {msg} does not exist in `{_safe_unparse(expr.value)}`.",
                        scopes,
                    )

        return _unknown_val()

    def _eval_attribute(self, expr: ast.Attribute, scopes: list[_ScopeFrame]) -> ValueInfo:
        line = getattr(expr, "lineno", 1)
        obj_val = self._eval_expr(expr.value, scopes)
        if obj_val.kind in _PROTOTYPES and not expr.attr.startswith("__"):
            proto = _PROTOTYPES[obj_val.kind]
            if not hasattr(proto, expr.attr):
                type_lbl = "NoneType" if obj_val.kind == "none" else obj_val.kind
                msg = f"'{type_lbl}' object has no attribute '{expr.attr}'"
                self._report(
                    "AttributeError",
                    line,
                    msg,
                    f"Line {line} will fail with AttributeError because `{type_lbl}` has no attribute `{expr.attr}`.",
                    scopes,
                )
        return _unknown_val()

    def _eval_call(self, expr: ast.Call, scopes: list[_ScopeFrame]) -> ValueInfo:
        line = getattr(expr, "lineno", 1)
        func_val = self._eval_expr(expr.func, scopes)
        arg_vals = [self._eval_expr(a, scopes) for a in expr.args]
        kw_vals = [(kw.arg, self._eval_expr(kw.value, scopes)) for kw in expr.keywords]

        # Calling a non-callable variable/literal (e.g. `list = []; list(1)` or `x = 5; x()`).
        if func_val.kind in _PROTOTYPES:
            type_lbl = "NoneType" if func_val.kind == "none" else func_val.kind
            msg = f"'{type_lbl}' object is not callable"
            self._report(
                "TypeError",
                line,
                msg,
                f"Line {line} will fail with TypeError because `{_safe_unparse(expr.func)}` is `{type_lbl}`, not a callable function.",
                scopes,
            )
            return _unknown_val()

        # Method calls on tracked lists/dicts (mutation tracking + empty pop / missing dict.pop).
        if isinstance(expr.func, ast.Attribute):
            recv = self._eval_expr(expr.func.value, scopes)
            method = expr.func.attr
            if recv.kind == "list":
                if method == "pop" and not arg_vals and recv.length == 0 and not recv.tainted:
                    msg = "pop from empty list"
                    self._report(
                        "IndexError",
                        line,
                        msg,
                        f"Line {line} will fail with IndexError because `.pop()` is called on an empty list.",
                        scopes,
                    )
                if method in ("append", "extend", "insert", "pop", "remove", "clear", "sort", "reverse"):
                    recv.tainted = True
                    recv.length = None
            elif recv.kind == "dict":
                if (
                    method == "pop"
                    and len(arg_vals) == 1
                    and not kw_vals
                    and recv.keys_exact
                    and not recv.tainted
                    and arg_vals[0].has_literal
                    and _is_hashable_literal(arg_vals[0].literal)
                    and recv.keys is not None
                    and arg_vals[0].literal not in recv.keys
                ):
                    msg = repr(arg_vals[0].literal)
                    self._report(
                        "KeyError",
                        line,
                        msg,
                        f"Line {line} will fail with KeyError because `{_safe_unparse(expr.func.value)}.pop({msg})` has no default and key {msg} is missing.",
                        scopes,
                    )
                if method in ("update", "pop", "popitem", "clear", "setdefault"):
                    recv.tainted = True
                    recv.keys_exact = False
            elif recv.kind == "str" and method in ("upper", "lower", "strip", "replace", "title"):
                return ValueInfo(kind="str")
            return _unknown_val()

        # Builtin calls (only when not shadowed in local/module scope).
        if isinstance(expr.func, ast.Name):
            fname = expr.func.id
            is_builtin = fname in _BUILTIN_NAMES and not any(
                fname in sc.assigned_so_far or fname in sc.maybe_assigned for sc in scopes
            )
            if is_builtin:
                return self._eval_builtin_call(fname, arg_vals, kw_vals, expr, scopes)

            # Same-file user function check + call-site argument propagation.
            if fname in self.module_defs and not any(
                fname in sc.assigned_so_far and sc.kind != "module" for sc in scopes
            ):
                return self._eval_user_call(
                    self.module_defs[fname], arg_vals, kw_vals, expr, scopes
                )

        # Unknown calls could mutate mutable containers passed in.
        for av in arg_vals:
            if av.kind in ("list", "dict", "set"):
                av.tainted = True
                av.length = None
                av.keys_exact = False

        return _unknown_val()

    def _eval_builtin_call(
        self,
        fname: str,
        arg_vals: list[ValueInfo],
        kw_vals: list[tuple[str | None, ValueInfo]],
        expr: ast.Call,
        scopes: list[_ScopeFrame],
    ) -> ValueInfo:
        line = getattr(expr, "lineno", 1)

        if fname == "len" and len(arg_vals) == 1 and not kw_vals:
            av = arg_vals[0]
            if av.kind in ("int", "float", "bool", "none"):
                type_lbl = "NoneType" if av.kind == "none" else av.kind
                msg = f"object of type '{type_lbl}' has no len()"
                self._report(
                    "TypeError",
                    line,
                    msg,
                    f"Line {line} will fail with TypeError because `len()` cannot be called on `{type_lbl}`.",
                    scopes,
                )
                return ValueInfo(kind="int")
            if av.length is not None and not av.tainted:
                return _literal_value_info(av.length)
            return ValueInfo(kind="int")

        if fname == "int" and len(arg_vals) == 1 and not kw_vals:
            av = arg_vals[0]
            if av.has_literal and av.kind == "str":
                try:
                    return _literal_value_info(int(av.literal))
                except ValueError as exc:
                    self._report(
                        "ValueError",
                        line,
                        str(exc),
                        f"Line {line} will fail with ValueError because {av.literal!r} cannot be converted to an integer.",
                        scopes,
                    )
            elif av.kind in ("list", "dict", "tuple", "set", "none"):
                type_lbl = "NoneType" if av.kind == "none" else av.kind
                msg = f"int() argument must be a string, a bytes-like object or a real number, not '{type_lbl}'"
                self._report(
                    "TypeError",
                    line,
                    msg,
                    f"Line {line} will fail with TypeError because `int()` cannot convert `{type_lbl}`.",
                    scopes,
                )
            return ValueInfo(kind="int")

        if fname == "float" and len(arg_vals) == 1 and not kw_vals:
            av = arg_vals[0]
            if av.has_literal and av.kind == "str":
                try:
                    return _literal_value_info(float(av.literal))
                except ValueError as exc:
                    self._report(
                        "ValueError",
                        line,
                        str(exc),
                        f"Line {line} will fail with ValueError because {av.literal!r} cannot be converted to a float.",
                        scopes,
                    )
            return ValueInfo(kind="float")

        if fname == "str":
            return ValueInfo(kind="str")

        if fname == "bool":
            return ValueInfo(kind="bool")

        if fname == "range":
            for av in arg_vals:
                if av.kind in ("str", "float", "list", "dict", "none"):
                    type_lbl = "NoneType" if av.kind == "none" else av.kind
                    msg = f"'{type_lbl}' object cannot be interpreted as an integer"
                    self._report(
                        "TypeError",
                        line,
                        msg,
                        f"Line {line} will fail with TypeError because `range()` requires integer arguments, not `{type_lbl}`.",
                        scopes,
                    )
                    break
            return ValueInfo(kind="range")

        if fname == "list":
            if not arg_vals and not kw_vals:
                return ValueInfo(kind="list", length=0, defined_via="[]")
            if len(arg_vals) == 1 and arg_vals[0].kind in ("int", "float", "bool", "none"):
                type_lbl = "NoneType" if arg_vals[0].kind == "none" else arg_vals[0].kind
                msg = f"'{type_lbl}' object is not iterable"
                self._report(
                    "TypeError",
                    line,
                    msg,
                    f"Line {line} will fail with TypeError because `list()` requires an iterable, not `{type_lbl}`.",
                    scopes,
                )
            return ValueInfo(kind="list")

        if fname == "dict":
            if not arg_vals and not kw_vals:
                return ValueInfo(kind="dict", length=0, keys=set(), keys_exact=True, defined_via="{}")
            return ValueInfo(kind="dict")

        if fname == "set":
            if not arg_vals and not kw_vals:
                return ValueInfo(kind="set", length=0, defined_via="set()")
            return ValueInfo(kind="set")

        if fname == "sum" and arg_vals:
            if arg_vals[0].kind in ("str", "int", "float", "none"):
                type_lbl = "NoneType" if arg_vals[0].kind == "none" else arg_vals[0].kind
                msg = f"'{type_lbl}' object is not iterable" if type_lbl != "str" else "unsupported operand type(s) for +: 'int' and 'str'"
                self._report(
                    "TypeError",
                    line,
                    msg,
                    f"Line {line} will fail with TypeError when calling `sum()` on `{type_lbl}`.",
                    scopes,
                )
            return _unknown_val()

        if fname == "divmod" and len(arg_vals) == 2:
            if arg_vals[1].has_literal and arg_vals[1].literal == 0:
                self._report(
                    "ZeroDivisionError",
                    line,
                    "integer division or modulo by zero",
                    f"Line {line} will fail with ZeroDivisionError because `divmod()` divisor is 0.",
                    scopes,
                )

        return _unknown_val()

    def _eval_user_call(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        arg_vals: list[ValueInfo],
        kw_vals: list[tuple[str | None, ValueInfo]],
        expr: ast.Call,
        scopes: list[_ScopeFrame],
    ) -> ValueInfo:
        line = getattr(expr, "lineno", 1)
        has_star_arg = any(isinstance(a, ast.Starred) for a in expr.args)
        has_kw_star = any(k is None for k, _ in kw_vals)

        # Signature arity check when call and definition are simple (no *args/**kwargs/decorators).
        if (
            not has_star_arg
            and not has_kw_star
            and not fn.decorator_list
            and fn.args.vararg is None
            and fn.args.kwarg is None
        ):
            pos_params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
            posonly_set = {a.arg for a in fn.args.posonlyargs}
            kw_params = {a.arg for a in fn.args.kwonlyargs}
            all_kw_capable = (set(pos_params) - posonly_set) | kw_params

            total_pos_defaults = len(fn.args.defaults)
            min_pos = len(pos_params) - total_pos_defaults
            max_pos = len(pos_params)

            if len(arg_vals) > max_pos:
                msg = f"{fn.name}() takes {max_pos} positional arguments but {len(arg_vals)} were given"
                self._report(
                    "TypeError",
                    line,
                    msg,
                    f"Line {line} will fail with TypeError: `{msg}`.",
                    scopes,
                )
                return _unknown_val()

            bound: dict[str, ValueInfo] = {}
            for idx, aval in enumerate(arg_vals):
                bound[pos_params[idx]] = aval

            for kname, kval in kw_vals:
                if kname not in all_kw_capable:
                    msg = f"{fn.name}() got an unexpected keyword argument '{kname}'"
                    self._report(
                        "TypeError",
                        line,
                        msg,
                        f"Line {line} will fail with TypeError: `{msg}`.",
                        scopes,
                    )
                    return _unknown_val()
                if kname in bound:
                    msg = f"{fn.name}() got multiple values for argument '{kname}'"
                    self._report(
                        "TypeError",
                        line,
                        msg,
                        f"Line {line} will fail with TypeError: `{msg}`.",
                        scopes,
                    )
                    return _unknown_val()
                bound[kname] = kval

            # Check missing required positional / kwonly arguments.
            missing_pos = [pos_params[i] for i in range(min_pos) if pos_params[i] not in bound]
            if missing_pos:
                joined = ", ".join(repr(p) for p in missing_pos)
                msg = f"{fn.name}() missing {len(missing_pos)} required positional argument(s): {joined}"
                self._report(
                    "TypeError",
                    line,
                    msg,
                    f"Line {line} will fail with TypeError: `{msg}`.",
                    scopes,
                )
                return _unknown_val()

            for kw_arg, kw_dflt in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
                if kw_dflt is None and kw_arg.arg not in bound:
                    msg = f"{fn.name}() missing 1 required keyword-only argument: '{kw_arg.arg}'"
                    self._report(
                        "TypeError",
                        line,
                        msg,
                        f"Line {line} will fail with TypeError: `{msg}`.",
                        scopes,
                    )
                    return _unknown_val()

            # Propagate concrete argument knowledge into the callee (depth <= 4).
            has_concrete = any(
                v.kind != "unknown" or v.has_literal or v.length is not None for v in bound.values()
            )
            if has_concrete and fn.name not in self.active_funcs and len(self.call_trace) < 4:
                arg_hints = [
                    f"{k}={v.defined_via or v.kind}"
                    for k, v in bound.items()
                    if v.defined_via or v.kind != "unknown"
                ]
                hint_txt = f" with {', '.join(arg_hints)}" if arg_hints else ""
                scope_name = scopes[-1].name
                scope_lbl = "at module top-level" if scope_name == "<module>" else f"in `{scope_name}()`"
                reason = (
                    f"Line {line} ({scope_lbl}) called `{_safe_unparse(expr)}`{hint_txt}, "
                    f"entering `{fn.name}()` at Line {fn.lineno}."
                )
                self.active_funcs.add(fn.name)
                self.call_trace.append({"line": line, "scope": scope_name, "reason": reason})
                try:
                    mod_scope = scopes[0]
                    self._scan_function(fn, [mod_scope], arg_bindings=bound)
                finally:
                    self.call_trace.pop()
                    self.active_funcs.discard(fn.name)

        return _unknown_val()


# ============================================================
# ISOLATED UNREACHED-FUNCTION CHECKER & SECONDARY SYNTAX SCAN
# ============================================================


def _function_is_safe_to_isolate(fn: ast.FunctionDef) -> bool:
    """Return True if `fn` has 0 required args and avoids destructive/blocking I/O."""
    if fn.decorator_list:
        return False
    required_pos = len(fn.args.posonlyargs) + len(fn.args.args) - len(fn.args.defaults)
    if required_pos > 0:
        return False
    if any(d is None for d in fn.args.kw_defaults):
        return False

    for node in ast.walk(fn):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _UNSAFE_ISOLATED_MODULES:
                    return False
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in _UNSAFE_ISOLATED_MODULES:
                return False
        elif isinstance(node, ast.Call):
            cname = _call_target_name(node)
            if cname in _UNSAFE_ISOLATED_CALLS:
                return False
        elif isinstance(node, ast.While):
            if isinstance(node.test, ast.Constant) and node.test.value is True:
                return False
    return True


def _run_isolated_function_checks(
    code: str,
    filepath: str,
    covered_functions: set[str],
    timeout: float,
) -> list[dict[str, Any]]:
    """Execute unreached 0-arg functions in one isolated subprocess without modifying files."""
    try:
        tree = ast.parse(code, filename=filepath)
    except SyntaxError:
        return []

    candidates: list[str] = []
    module_assigned: set[str] = set()

    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name not in covered_functions and _function_is_safe_to_isolate(stmt):
                candidates.append(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                module_assigned.update(_extract_target_names(t))
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            module_assigned.update(_extract_target_names(stmt.target))

    if not candidates:
        return []

    # Build an in-memory harness that compiles AST keeping exact original line numbers.
    harness = """
import ast, json, sys, traceback

filepath = sys.argv[1]
candidates = json.loads(sys.argv[2])
code = sys.stdin.read()
tree = ast.parse(code, filename=filepath)

safe_body = []
for stmt in tree.body:
    if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        safe_body.append(stmt)
    elif isinstance(stmt, ast.Assign) and not any(isinstance(n, ast.Call) for n in ast.walk(stmt.value)):
        safe_body.append(stmt)
    elif isinstance(stmt, ast.AnnAssign) and (stmt.value is None or not any(isinstance(n, ast.Call) for n in ast.walk(stmt.value))):
        safe_body.append(stmt)

mod = ast.Module(body=safe_body, type_ignores=[])
ast.fix_missing_locations(mod)
ns = {"__name__": "__bugscan_isolated__", "__file__": filepath}
try:
    exec(compile(mod, filepath, "exec"), ns)
except Exception:
    print("[]")
    sys.exit(0)

failures = []
for fn_name in candidates:
    fn = ns.get(fn_name)
    if not callable(fn):
        continue
    try:
        fn()
    except Exception as exc:
        failures.append({
            "function": fn_name,
            "error_type": type(exc).__name__,
            "message": str(exc) or type(exc).__name__,
            "traceback": traceback.format_exc(),
        })
print(json.dumps(failures))
"""

    cwd = str(Path(filepath).resolve().parent) if filepath != "<string>" else os.getcwd()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", harness, filepath, json.dumps(candidates)],
            input=code,
            capture_output=True,
            text=True,
            timeout=min(timeout, 2.5),
            cwd=cwd,
        )
    except Exception:
        return []

    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    try:
        raw_failures = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return []

    bugs: list[dict[str, Any]] = []
    for item in raw_failures:
        err_type = item.get("error_type", "RuntimeError")
        err_msg = item.get("message", "")
        tb_text = item.get("traceback", "")

        # Skip NameErrors for module-level globals whose call-based initialization was skipped.
        if err_type == "NameError":
            m = re.search(r"name '([^']+)' is not defined", err_msg)
            if m and m.group(1) in module_assigned:
                continue

        call_path, steps = _build_runtime_trace_steps(
            traceback_text=tb_text,
            code=code,
            filepath=filepath,
            error_type=err_type,
            error_message=err_msg,
        )
        # Drop the outer `<module>` harness frame (`exec(compile(...))`) if present.
        steps = [
            s
            for s in steps
            if not (s["function"] == "<module>" and s["short_file"] in ("<string>", "scan.py"))
        ]
        if not steps:
            continue

        crash_line = steps[-1]["line"]
        call_path = " -> ".join(f"Line {s['line']}" for s in steps)
        diag = diagnose_runtime_error(err_type, err_msg, code_line=steps[-1]["code"])
        snippet = build_code_snippet(code=code, line_number=crash_line)

        bugs.append(
            {
                "source": "isolated_runtime",
                "file": filepath,
                "error_type": err_type,
                "message": err_msg,
                "line": crash_line,
                "call_path": call_path,
                "trace_steps": steps,
                "code_snippet": snippet,
                "ml_prediction": None,
                "confidence": None,
                "ml": None,
                "explanation": diag["explanation"],
                "solution": diag["solution"],
                "example": diag.get("example", ""),
                "traceback": tb_text,
            }
        )

    return bugs


def _scan_additional_syntax_issues(
    code: str,
    filepath: str,
    primary_line: int | None,
) -> list[dict[str, Any]]:
    """Detect high-confidence secondary syntax errors when ast.parse stopped early."""
    lines = code.splitlines()
    short_file = Path(filepath).name if filepath != "<string>" else "<string>"
    extra: list[dict[str, Any]] = []

    header_re = re.compile(
        r"^\s*(if|elif|else|for|while|def|class|try|except|finally|with)\b(.*)$"
    )
    cond_assign_re = re.compile(r"^\s*(if|elif|while)\b(.*)$")

    for idx, raw_line in enumerate(lines, start=1):
        if idx == primary_line:
            continue
        stripped_no_comment = raw_line.split("#", 1)[0].rstrip()
        if not stripped_no_comment.strip():
            continue

        # Balanced brackets on this single line prevents false positives on multi-line statements.
        balanced = (
            stripped_no_comment.count("(") == stripped_no_comment.count(")")
            and stripped_no_comment.count("[") == stripped_no_comment.count("]")
            and stripped_no_comment.count("{") == stripped_no_comment.count("}")
        )
        if not balanced:
            continue

        cond_m = cond_assign_re.match(stripped_no_comment)
        if cond_m and re.search(r"[^=!<>:]=[^=]", cond_m.group(2)):
            kw = cond_m.group(1)
            msg = "invalid syntax. Maybe you meant '==' or ':=' instead of '='?"
            snippet = build_code_snippet(code=code, line_number=idx)
            reason = (
                f"Line {idx} uses assignment `=` inside a `{kw}` condition instead of `==`."
            )
            extra.append(
                {
                    "source": "syntax",
                    "file": filepath,
                    "error_type": "SyntaxError",
                    "message": msg,
                    "line": idx,
                    "call_path": f"Line {idx}",
                    "trace_steps": [
                        {
                            "file": filepath,
                            "short_file": short_file,
                            "line": idx,
                            "function": "<module>",
                            "code": raw_line.strip(),
                            "reason": reason,
                            "code_snippet": snippet,
                            "repeat_count": None,
                        }
                    ],
                    "code_snippet": snippet,
                    "ml_prediction": None,
                    "confidence": None,
                    "ml": None,
                    "explanation": reason,
                    "solution": "Replace `=` with `==` to compare values.",
                    "example": f"{kw} x == 5:\n    print('match')",
                    "traceback": "",
                }
            )
            continue

        hdr_m = header_re.match(stripped_no_comment)
        if hdr_m and not stripped_no_comment.endswith(":"):
            kw = hdr_m.group(1)
            # Only flag if the next non-empty line is indented more than this header.
            cur_indent = len(raw_line) - len(raw_line.lstrip())
            next_indented = False
            for nxt in lines[idx:]:
                if nxt.strip() and not nxt.lstrip().startswith("#"):
                    next_indented = (len(nxt) - len(nxt.lstrip())) > cur_indent
                    break
            if next_indented:
                msg = "expected ':'"
                snippet = build_code_snippet(code=code, line_number=idx)
                reason = f"Line {idx} (`{kw}` statement) is missing a trailing colon `:`."
                extra.append(
                    {
                        "source": "syntax",
                        "file": filepath,
                        "error_type": "SyntaxError",
                        "message": msg,
                        "line": idx,
                        "call_path": f"Line {idx}",
                        "trace_steps": [
                            {
                                "file": filepath,
                                "short_file": short_file,
                                "line": idx,
                                "function": "<module>",
                                "code": raw_line.strip(),
                                "reason": reason,
                                "code_snippet": snippet,
                                "repeat_count": None,
                            }
                        ],
                        "code_snippet": snippet,
                        "ml_prediction": None,
                        "confidence": None,
                        "ml": None,
                        "explanation": reason,
                        "solution": f"Add `:` at the end of the `{kw}` statement.",
                        "example": "",
                        "traceback": "",
                    }
                )

    return extra


# ============================================================
# RESULT AGGREGATION & ML ENRICHMENT
# ============================================================


def _build_primary_bug(result: dict[str, Any]) -> dict[str, Any] | None:
    kind = result["kind"]
    if kind not in ("syntax", "runtime", "timeout", "execution_failure"):
        return None

    filepath = result["file"]
    code = result.get("code", "")
    error_type = result.get("error_type") or kind.upper()
    message = result.get("message", "")
    line = result.get("line")

    if kind == "runtime":
        call_path, steps = _build_runtime_trace_steps(
            traceback_text=result.get("traceback", ""),
            code=code,
            filepath=filepath,
            error_type=error_type,
            error_message=message,
            fallback_line=line,
            fallback_snippet=result.get("code_snippet"),
            fallback_reason=result.get("explanation", ""),
        )
    else:
        call_path = f"Line {line}" if line else ""
        steps = []
        if line:
            lines = code.splitlines()
            line_text = lines[line - 1].strip() if 1 <= line <= len(lines) else ""
            short_file = Path(filepath).name if filepath != "<string>" else "<string>"
            steps.append(
                {
                    "file": filepath,
                    "short_file": short_file,
                    "line": line,
                    "function": "<module>",
                    "code": line_text,
                    "reason": result.get("explanation") or message,
                    "code_snippet": result.get("code_snippet"),
                    "repeat_count": None,
                }
            )

    return {
        "source": kind,
        "file": filepath,
        "error_type": error_type,
        "message": message,
        "line": line,
        "call_path": call_path,
        "trace_steps": steps,
        "code_snippet": result.get("code_snippet"),
        "ml_prediction": result.get("ml_prediction"),
        "confidence": result.get("confidence"),
        "ml": result.get("ml"),
        "explanation": result.get("explanation", ""),
        "solution": result.get("solution", ""),
        "example": result.get("example", ""),
        "traceback": result.get("traceback", ""),
    }


def _collect_all_bugs_for_file(
    result: dict[str, Any],
    syntax_only: bool,
    timeout: float,
) -> None:
    """Populate `result['bugs']` with primary crash + isolated + static AST bugs."""
    code = result.get("code", "")
    filepath = result["file"]
    bugs: list[dict[str, Any]] = []

    primary = _build_primary_bug(result)
    if primary is not None:
        bugs.append(primary)

    if result["kind"] == "syntax":
        bugs.extend(
            _scan_additional_syntax_issues(
                code=code,
                filepath=filepath,
                primary_line=result.get("line"),
            )
        )
    elif not syntax_only and result["kind"] not in ("timeout", "execution_failure") and code.strip():
        covered_funcs: set[str] = set()
        if primary:
            for step in primary.get("trace_steps", []):
                if step.get("function") and step["function"] != "<module>":
                    covered_funcs.add(step["function"])

        # 1. Isolated runtime checks on unreached 0-arg functions
        isolated_bugs = _run_isolated_function_checks(
            code=code,
            filepath=filepath,
            covered_functions=covered_funcs,
            timeout=timeout,
        )
        bugs.extend(isolated_bugs)

        # 2. Static AST + dataflow + call-graph checks across the entire file
        try:
            static_bugs = _StaticBugScanner(code=code, filepath=filepath).scan()
        except SyntaxError:
            static_bugs = []
        bugs.extend(static_bugs)

    # Deduplicate by (error_type, line), keeping highest-priority / richest entry.
    priority = {"runtime": 0, "syntax": 0, "timeout": 0, "execution_failure": 0, "isolated_runtime": 1, "static_ast": 2}
    deduped: dict[tuple[str, int | None], dict[str, Any]] = {}
    for bug in bugs:
        key = (bug["error_type"], bug.get("line"))
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = bug
        else:
            existing_score = (
                priority.get(existing["source"], 9),
                -len(existing.get("trace_steps", [])),
            )
            new_score = (
                priority.get(bug["source"], 9),
                -len(bug.get("trace_steps", [])),
            )
            if new_score < existing_score:
                deduped[key] = bug

    ordered = sorted(
        deduped.values(),
        key=lambda b: (
            0 if b["source"] in ("runtime", "syntax", "timeout", "execution_failure") else 1,
            b.get("line") or 0,
            b["error_type"],
        ),
    )

    src_index = _SourceIndex(primary_file=filepath, primary_code=code)
    for idx, bug in enumerate(ordered, start=1):
        bug["bug_number"] = idx
        if bug.get("error_type") == "ZeroDivisionError" and bug.get("line"):
            denom = _find_divisor_expr(src_index.get_tree(filepath), bug["line"])
            if denom:
                bug["explanation"] = f"Division or modulo by zero occurred (`{denom}` evaluated to 0)."

    result["bugs"] = ordered
    result["bug_count"] = len(ordered)

    if ordered:
        first = ordered[0]
        if result["kind"] == "success":
            result["kind"] = "static"
            result["error_type"] = first["error_type"]
            result["line"] = first["line"]
            result["line_number"] = first["line"]
            result["code_snippet"] = first["code_snippet"]
            result["message"] = first["message"]
        result["explanation"] = first["explanation"]
        result["solution"] = first["solution"]
        result["example"] = first["example"]


def _enrich_bugs_ml(results: list[dict[str, Any]]) -> None:
    """Load `error_model.pkl` once and predict category/confidence for every detected bug."""
    all_bugs: list[dict[str, Any]] = []
    for res in results:
        for bug in res.get("bugs", []):
            if bug["source"] in ("runtime", "isolated_runtime", "static_ast"):
                all_bugs.append(bug)

    if not all_bugs:
        return

    model, _ = load_model()
    if model is None:
        return

    for bug in all_bugs:
        err_type = bug.get("error_type", "")
        msg = bug.get("message", "")
        tb_or_hint = bug.get("traceback") or f"{err_type} {msg}".strip()
        ml_input_msg = f"{err_type} {msg}".strip() if bug["source"] == "static_ast" else msg
        ml_result = perform_ml_prediction(model, ml_input_msg, tb_or_hint)
        bug["ml"] = ml_result
        bug["ml_prediction"] = ml_result["prediction"]
        bug["confidence"] = ml_result["confidence"]

    for res in results:
        bugs = res.get("bugs", [])
        if bugs:
            res["ml"] = bugs[0].get("ml")
            res["ml_prediction"] = bugs[0].get("ml_prediction")
            res["confidence"] = bugs[0].get("confidence")


# ============================================================
# TERMINAL & JSON RENDERING
# ============================================================


def _print_code_snippet(
    snippet: dict[str, Any] | None,
    color: Palette,
    indent: str = "    ",
) -> None:
    if not snippet or not snippet.get("lines"):
        return

    lines = snippet["lines"]
    width = max(len(str(entry["line_number"])) for entry in lines)
    caret_line = snippet.get("caret_line")

    for entry in lines:
        num = f"{entry['line_number']:>{width}}"
        text = entry["text"]
        if entry["is_error"]:
            prefix = color.red(f"{indent}> {num} |")
            body = f" {color.bold(text)}" if text else ""
            print(f"{prefix}{body}")
            if caret_line:
                pad = " " * width
                print(f"{indent}  {color.dim(pad + ' |')} {color.yellow(caret_line)}")
        else:
            prefix = color.dim(f"{indent}  {num} |")
            body = f" {color.dim(text)}" if text else ""
            print(f"{prefix}{body}")


def _source_label(source: str) -> str:
    return {
        "runtime": "Runtime Traceback",
        "isolated_runtime": "Isolated Function Check",
        "static_ast": "Static AST Inspection",
        "syntax": "Syntax Parser",
        "timeout": "Execution Timeout",
        "execution_failure": "Execution Failure",
    }.get(source, source)


def _print_bug_block(bug: dict[str, Any], color: Palette) -> None:
    num = bug["bug_number"]
    err_type = bug.get("error_type") or "Error"
    msg = bug.get("message", "")
    header_msg = f": {msg}" if msg and msg != err_type else ""

    print(
        f"  {color.red(f'[Bug {num}]')} {color.bold(color.red(err_type))}"
        f"{color.yellow(header_msg)}"
    )
    print(f"    {color.dim('Detected via:')}  {_source_label(bug['source'])}")

    if bug.get("call_path"):
        print(f"    {color.cyan('Call Path:')}     {color.bold(bug['call_path'])}")

    steps = bug.get("trace_steps", [])
    if steps:
        print(f"    {color.cyan('Step-by-Step Line Trace:')}")
        total = len(steps)
        for idx, step in enumerate(steps, start=1):
            loc = f"{step['short_file']}:{step['line']}"
            scope = f"in {step['function']}" if step.get("function") else ""
            is_last = idx == total
            tag = color.red(" <-- ERROR LINE") if is_last else ""
            print(f"      {color.bold(f'{idx}.')} {color.bold(loc)} {color.dim(f'({scope})')}{tag}")
            if step.get("code"):
                print(f"         {color.dim('Code:')}   {step['code']}")
            if step.get("reason"):
                print(f"         {color.cyan('Reason:')} {step['reason']}")

    snippet = bug.get("code_snippet")
    if snippet:
        err_line = bug.get("line")
        label = f"Code Context (Line {err_line}):" if err_line else "Code Context:"
        print(f"    {color.cyan(label)}")
        _print_code_snippet(snippet, color, indent="      ")

    if bug.get("ml_prediction"):
        confidence = bug.get("confidence")
        conf_str = f" ({confidence:.2f}%)" if confidence is not None else ""
        print(
            f"    {color.magenta('ML Category:')}   {bug['ml_prediction']}{conf_str}"
        )

    if bug.get("explanation"):
        print(f"    {color.cyan('Root Cause:')}    {bug['explanation']}")

    if bug.get("solution"):
        print(f"    {color.green('Suggested Fix:')} {bug['solution']}")

    example = bug.get("example")
    if example:
        print(f"    {color.dim('Example:')}")
        for line in example.splitlines():
            print(f"      {color.dim(line)}")

    print()


def _print_issue(result: dict[str, Any], color: Palette) -> None:
    bugs = result.get("bugs", [])
    bug_count = len(bugs)
    count_label = f"({bug_count} bug{'s' if bug_count != 1 else ''} found)"
    print(f"{color.red('[FAIL]')} {color.bold(result['file'])}  {color.yellow(count_label)}")
    print()

    for bug in bugs:
        _print_bug_block(bug, color)


def _to_json_bug(bug: dict[str, Any]) -> dict[str, Any]:
    return {
        "bug_number": bug["bug_number"],
        "source": bug["source"],
        "error_type": bug["error_type"],
        "message": bug["message"],
        "line": bug["line"],
        "call_path": bug["call_path"],
        "trace_steps": [
            {
                "file": s["file"],
                "line": s["line"],
                "function": s["function"],
                "code": s["code"],
                "reason": s["reason"],
            }
            for s in bug.get("trace_steps", [])
        ],
        "code_snippet": bug.get("code_snippet"),
        "ml_prediction": bug.get("ml_prediction"),
        "confidence": bug.get("confidence"),
        "explanation": bug.get("explanation", ""),
        "solution": bug.get("solution", ""),
        "example": bug.get("example", ""),
    }


def _to_json_item(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "file": result["file"],
        "kind": result["kind"],
        "error_type": result.get("error_type"),
        "line": result.get("line"),
        "bug_count": result.get("bug_count", 0),
        "bugs": [_to_json_bug(b) for b in result.get("bugs", [])],
        "code_snippet": result.get("code_snippet"),
        "message": result.get("message", ""),
        "ml_prediction": result.get("ml_prediction"),
        "confidence": result.get("confidence"),
        "explanation": result.get("explanation", ""),
        "solution": result.get("solution", ""),
        "example": result.get("example", ""),
        "duration_ms": result.get("duration_ms", 0.0),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = Path(args.target)

    if not target.exists():
        if args.json:
            print(json.dumps({"error": f"Path not found: {args.target}"}))
        else:
            print(f"Error: Path not found: {args.target}", file=sys.stderr)
        return 2

    if args.timeout <= 0:
        if args.json:
            print(json.dumps({"error": "--timeout must be greater than 0"}))
        else:
            print("Error: --timeout must be greater than 0", file=sys.stderr)
        return 2

    started_at = time.perf_counter()
    exclude_dirs = _parse_excludes(args.exclude)

    results = scan_path(
        target_path=target,
        model=None,
        syntax_only=args.syntax_only,
        exclude_dirs=exclude_dirs,
        timeout=args.timeout,
    )

    for res in results:
        _collect_all_bugs_for_file(
            res,
            syntax_only=args.syntax_only,
            timeout=args.timeout,
        )

    if not args.syntax_only:
        _enrich_bugs_ml(results)

    total_duration = time.perf_counter() - started_at
    error_results = [r for r in results if r["kind"] in ERROR_KINDS]
    total_count = len(results)
    error_count = len(error_results)
    passed_count = total_count - error_count
    total_bugs = sum(r.get("bug_count", 0) for r in error_results)

    if args.json:
        visible = error_results if args.errors_only else results
        payload = {
            "target": str(target),
            "syntax_only": args.syntax_only,
            "summary": {
                "total": total_count,
                "passed": passed_count,
                "errors": error_count,
                "total_bugs": total_bugs,
                "duration_s": round(total_duration, 3),
            },
            "results": [_to_json_item(item) for item in visible],
        }
        print(json.dumps(payload, indent=2))
        return 1 if error_count > 0 else 0

    use_color = (
        not args.no_color
        and sys.stdout.isatty()
        and os.environ.get("NO_COLOR") is None
    )
    color = Palette(enabled=use_color)

    if total_count == 0:
        print(color.yellow(f"No Python (.py) files found under: {target}"))
        print(
            f"Scanned 0 files in {total_duration:.2f}s | Passed: 0 | Errors: 0"
        )
        return 0

    for result in results:
        if result["kind"] in ERROR_KINDS:
            _print_issue(result, color)
        elif not args.errors_only:
            duration = result.get("duration_ms", 0.0)
            print(
                f"{color.green('[OK]')}   {result['file']} "
                f"{color.dim(f'({duration:.0f} ms)')}"
            )

    summary = (
        f"Scanned {total_count} file{'s' if total_count != 1 else ''} "
        f"in {total_duration:.2f}s | Passed: {passed_count} | Errors: {error_count}"
        + (f" ({total_bugs} bug{'s' if total_bugs != 1 else ''})" if total_bugs else "")
    )
    print("-" * len(summary))
    print(color.bold(summary))

    return 1 if error_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
